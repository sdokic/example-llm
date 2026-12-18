using Llm.Core.Model;
using Llm.Core.Tensors;

namespace Llm.Core.Training;

/// <summary>
/// Loss and hand-written backpropagation. The forward pass is
/// the <c>Llm.Core</c> forward pass in trace mode: this class
/// only reads the traced activations (they are shared references
/// and are never written). The one value it recomputes is
/// the LayerNorm mean and inverse standard deviation,
/// which the backward formula needs and the trace does not hold.
/// </summary>
public static class Backward
{
   /// <summary>
   /// Mean cross-entropy of next-token prediction over all predicted
   /// positions of all windows, and its gradient with
   /// respect to every parameter. Each window has at least 2 tokens:
   /// all but the last are the input, all but the first are the targets.
   /// </summary>
   public static (float Loss, ModelGradients Gradients) LossAndGradients(ModelWeights weights, IReadOnlyList<int[]> windows, CancellationToken cancellationToken = default)
   {
      ArgumentNullException.ThrowIfNull(weights);

      var count = CountPredictions(windows);
      var gradients = ModelGradients.Zeros(weights.Spec);
      var model = new Transformer(weights);
      var total = 0.0;

      foreach (var window in windows)
      {
         cancellationToken.ThrowIfCancellationRequested();
         var input = window[..^1];
         var targets = window[1..];
         var trace = new ForwardTrace();
         model.Forward(input, trace, cancellationToken: cancellationToken);
         total += SumCrossEntropy(trace["probabilities"], targets);
         BackwardWindow(weights, trace, input, targets, 1f / count, gradients, null, cancellationToken);
      }

      return ((float)(total / count), gradients);
   }

   /// <summary>
   /// One training window, inspected: the forward trace, the loss of every position, and the gradient of the mean loss
   /// with respect to every differentiable intermediate value and every parameter. The loss and the parameter gradients
   /// are the ones <see cref="LossAndGradients"/> gives for the same single window (recording does not change them).
   /// </summary>
   /// <param name="window">The whole window: 2 to context length + 1 tokens. All but the last are the input, all but the first the targets.</param>
   public static BackwardInspection Inspect(ModelWeights weights, int[] window, CancellationToken cancellationToken = default)
   {
      ArgumentNullException.ThrowIfNull(weights);
      ArgumentNullException.ThrowIfNull(window);
      CountPredictions([window]);
      cancellationToken.ThrowIfCancellationRequested();

      var count = window.Length - 1;
      var input = window[..^1];
      var targets = window[1..];
      var gradients = ModelGradients.Zeros(weights.Spec);
      var trace = new ForwardTrace();
      new Transformer(weights).Forward(input, trace, cancellationToken: cancellationToken);
      var probabilities = trace["probabilities"];
      var total = SumCrossEntropy(probabilities, targets);

      var recorder = new BackwardTrace();
      BackwardWindow(weights, trace, input, targets, 1f / count, gradients, recorder, cancellationToken);

      var positions = new PositionResult[count];
      var indicators = new Tensor(probabilities.Shape);
      for (var i = 0; i < count; i++)
      {
         var p = probabilities[i, targets[i]];
         positions[i] = new PositionResult(i, input[i], targets[i], p, (float)-Math.Log(p));
         indicators[i, targets[i]] = 1f;
      }

      return new BackwardInspection(window, input, targets, trace, positions, indicators, (float)(total / count), recorder, gradients);
   }

   /// <summary>
   /// Changes one weight by <paramref name="step"/> on a temporary copy, reruns the loss of the same window and compares
   /// it with the first-order prediction <c>gradient * step</c>. The original weights are never changed.
   /// </summary>
   /// <param name="gradient">The gradient of the mean loss for that weight (from <see cref="Inspect"/>).</param>
   public static NudgeResult Nudge(ModelWeights weights, int[] window, string tensor, int index, float step, float gradient, CancellationToken cancellationToken = default)
   {
      ArgumentNullException.ThrowIfNull(weights);
      ArgumentNullException.ThrowIfNull(window);
      cancellationToken.ThrowIfCancellationRequested();

      var oldValue = weights.Get(tensor).Data[index];
      var newValue = oldValue + step;
      var edited = weights.WithValue(tensor, index, newValue);
      var before = Loss(weights, [window], cancellationToken);
      var after = Loss(edited, [window], cancellationToken);
      return new NudgeResult(tensor, index, step, oldValue, newValue, newValue - oldValue, gradient, before, after, (double)gradient * step, after - before);
   }

   /// <summary>
   /// The same loss without gradients, as a
   /// double so the finite-difference check does not lose precision
   /// to float rounding (used for validation too).
   /// </summary>
   public static double Loss(ModelWeights weights, IReadOnlyList<int[]> windows, CancellationToken cancellationToken = default)
   {
      ArgumentNullException.ThrowIfNull(weights);

      var count = CountPredictions(windows);
      var model = new Transformer(weights);
      var total = 0.0;
      foreach (var window in windows)
      {
         cancellationToken.ThrowIfCancellationRequested();
         var result = model.Forward(window[..^1], cancellationToken: cancellationToken);
         total += SumCrossEntropy(result.Probabilities, window[1..]);
      }

      return total / count;
   }

   /// <summary>
   /// The loss of one window, taken from probabilities:
   /// the mean of -log(probability of the correct next token).
   /// </summary>
   public static double SumCrossEntropy(Tensor probabilities, int[] targets)
   {
      var sum = 0.0;
      for (var t = 0; t < targets.Length; t++)
      {
         sum -= Math.Log(probabilities[t, targets[t]]);
      }

      return sum;
   }

   private static int CountPredictions(IReadOnlyList<int[]> windows)
   {
      ArgumentNullException.ThrowIfNull(windows);

      if (windows.Count == 0)
      {
         throw new ArgumentException("At least one window is needed.", nameof(windows));
      }

      var count = 0;
      foreach (var window in windows)
      {
         if (window.Length < 2)
         {
            throw new ArgumentException("Every window needs at least 2 tokens.", nameof(windows));
         }

         count += window.Length - 1;
      }

      return count;
   }

   private static void BackwardWindow(ModelWeights w, ForwardTrace trace, int[] input, int[] targets, float scale, ModelGradients g, BackwardTrace? rec, CancellationToken ct)
   {
      var cfg = w.Config;
      var t = input.Length;
      var d = cfg.DModel;

      // Fused softmax and cross-entropy: dLogits = (p - onehot) * scale
      var probs = trace["probabilities"];
      var dLogits = new Tensor(probs.Shape);
      for (var i = 0; i < t; i++)
      {
         for (var j = 0; j < probs.Cols; j++)
         {
            dLogits[i, j] = probs[i, j] * scale;
         }

         dLogits[i, targets[i]] -= scale;
      }

      if (rec is not null)
      {
         // d(mean loss)/d(probability) = -scale / p at each target, zero elsewhere. dLogits above is the fused form.
         var dProbs = new Tensor(probs.Shape);
         for (var i = 0; i < t; i++)
         {
            dProbs[i, targets[i]] = -scale / probs[i, targets[i]];
         }

         rec.Record("probabilities", dProbs);
         rec.Record("logits", dLogits);
      }

      ct.ThrowIfCancellationRequested();

      // Output projection: logits = lnF * E^T (E is the tied token embedding)
      var embedding = w.Get(ParamNames.TokEmb);
      var dLnF = TensorOps.MatMul(dLogits, embedding);
      AddTo(g[ParamNames.TokEmb], TensorOps.MatMul(TensorOps.Transpose(dLogits), trace["ln_f"]));
      var dResid2 = LayerNormBackward(
          trace["block0.resid2"], w.Get(ParamNames.LnFGain), dLnF, g[ParamNames.LnFGain], g[ParamNames.LnFBias]);
      rec?.Record("ln_f", dLnF);
      rec?.Record("block0.resid2", dResid2);
      rec?.Record("block0.ffn.out", dResid2);
      ct.ThrowIfCancellationRequested();

      // Feed-forward sub-layer: resid2 = resid1 + ffnOut
      var dResid1 = dResid2.Clone();
      AddTo(g[ParamNames.B2], ColumnSums(dResid2));
      AddTo(g[ParamNames.W2], TensorOps.MatMul(TensorOps.Transpose(trace["block0.ffn.act"]), dResid2));
      var dAct = TensorOps.MatMul(dResid2, TensorOps.Transpose(w.Get(ParamNames.W2)));
      var dPre = GeluBackward(trace["block0.ffn.pre"], dAct);
      AddTo(g[ParamNames.B1], ColumnSums(dPre));
      AddTo(g[ParamNames.W1], TensorOps.MatMul(TensorOps.Transpose(trace["block0.ln2"]), dPre));
      var dLn2 = TensorOps.MatMul(dPre, TensorOps.Transpose(w.Get(ParamNames.W1)));
      AddTo(dResid1, LayerNormBackward(
          trace["block0.resid1"], w.Get(ParamNames.Ln2Gain), dLn2, g[ParamNames.Ln2Gain], g[ParamNames.Ln2Bias]));
      rec?.Record("block0.ffn.act", dAct);
      rec?.Record("block0.ffn.pre", dPre);
      rec?.Record("block0.ln2", dLn2);
      rec?.Record("block0.resid1", dResid1);
      rec?.Record("block0.attn.out", dResid1);
      ct.ThrowIfCancellationRequested();

      // Attention sub-layer: resid1 = x + attnOut
      var dX = dResid1.Clone();
      AddTo(g[ParamNames.Wo], TensorOps.MatMul(TensorOps.Transpose(trace["block0.attn.concat"]), dResid1));
      var dConcat = TensorOps.MatMul(dResid1, TensorOps.Transpose(w.Get(ParamNames.Wo)));
      var dQ = new Tensor([t, d]);
      var dK = new Tensor([t, d]);
      var dV = new Tensor([t, d]);
      var hs = cfg.HeadSize;
      var attnScale = 1f / MathF.Sqrt(hs);

      rec?.Record("block0.attn.concat", dConcat);

      for (var h = 0; h < cfg.Heads; h++)
      {
         ct.ThrowIfCancellationRequested();
         var prefix = $"block0.attn.head{h}.";
         var dOut = TensorOps.SliceColumns(dConcat, h * hs, hs);
         var weights = trace[prefix + "weights"];
         var dWeights = TensorOps.MatMul(dOut, TensorOps.Transpose(trace[prefix + "v"]));
         var dVh = TensorOps.MatMul(TensorOps.Transpose(weights), dOut);

         // Softmax backward per row; future positions get no gradient (they were masked)
         // dScoresRaw is the derivative of the (already scaled) forward scores; dScores also carries the 1/sqrt(headSize)
         // factor of scores = Q K^T * scale, which is what the Q and K gradients need.
         var dScoresRaw = new Tensor(weights.Shape);
         var dScores = new Tensor(weights.Shape);
         for (var i = 0; i < t; i++)
         {
            var dot = 0f;
            for (var j = 0; j <= i; j++)
            {
               dot += dWeights[i, j] * weights[i, j];
            }

            for (var j = 0; j <= i; j++)
            {
               var raw = weights[i, j] * (dWeights[i, j] - dot);
               dScoresRaw[i, j] = raw;
               dScores[i, j] = raw * attnScale;
            }
         }

         var dQh = TensorOps.MatMul(dScores, trace[prefix + "k"]);
         var dKh = TensorOps.MatMul(TensorOps.Transpose(dScores), trace[prefix + "q"]);
         if (rec is not null)
         {
            rec.Record(prefix + "output", dOut);
            rec.Record(prefix + "weights", dWeights);
            rec.Record(prefix + "masked_scores", dScoresRaw);
            rec.Record(prefix + "scores", dScoresRaw);
            rec.Record(prefix + "q", dQh);
            rec.Record(prefix + "k", dKh);
            rec.Record(prefix + "v", dVh);
         }

         PlaceColumns(dQ, dQh, h * hs);
         PlaceColumns(dK, dKh, h * hs);
         PlaceColumns(dV, dVh, h * hs);
      }

      var ln1 = trace["block0.ln1"];
      var ln1T = TensorOps.Transpose(ln1);
      AddTo(g[ParamNames.Wq], TensorOps.MatMul(ln1T, dQ));
      AddTo(g[ParamNames.Wk], TensorOps.MatMul(ln1T, dK));
      AddTo(g[ParamNames.Wv], TensorOps.MatMul(ln1T, dV));
      var dLn1 = TensorOps.MatMul(dQ, TensorOps.Transpose(w.Get(ParamNames.Wq)));
      AddTo(dLn1, TensorOps.MatMul(dK, TensorOps.Transpose(w.Get(ParamNames.Wk))));
      AddTo(dLn1, TensorOps.MatMul(dV, TensorOps.Transpose(w.Get(ParamNames.Wv))));
      AddTo(dX, LayerNormBackward(
          trace["embedding_sum"], w.Get(ParamNames.Ln1Gain), dLn1, g[ParamNames.Ln1Gain], g[ParamNames.Ln1Bias]));
      if (rec is not null)
      {
         rec.Record("block0.attn.q", dQ);
         rec.Record("block0.attn.k", dK);
         rec.Record("block0.attn.v", dV);
         rec.Record("block0.ln1", dLn1);
         rec.Record("embedding_sum", dX);
         rec.Record("tok_embedding", dX);
         rec.Record("pos_embedding", dX);
      }

      // Embeddings: x = tok_emb[token] + pos_emb[position]. The token table also received the output-side gradient above.
      var dTok = g[ParamNames.TokEmb];
      var dPos = g[ParamNames.PosEmb];
      for (var i = 0; i < t; i++)
      {
         for (var j = 0; j < d; j++)
         {
            dTok[input[i], j] += dX[i, j];
            dPos[i, j] += dX[i, j];
         }
      }
   }

   /// <summary>
   /// LayerNorm backward. Adds to <paramref name="dGain"/>
   /// and <paramref name="dBias"/> and returns the gradient with respect
   /// to the input:
   /// <c>inv * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))</c>.
   /// </summary>
   private static Tensor LayerNormBackward(Tensor x, Tensor gain, Tensor dy, Tensor dGain, Tensor dBias)
   {
      var dx = new Tensor(x.Shape);
      var n = x.Cols;
      var xhat = new float[n];
      var dxhat = new float[n];
      for (var i = 0; i < x.Rows; i++)
      {
         var row = x.Row(i);
         var mean = 0f;
         foreach (var v in row)
         {
            mean += v;
         }

         mean /= n;
         var variance = 0f;
         foreach (var v in row)
         {
            variance += (v - mean) * (v - mean);
         }

         variance /= n;
         var inv = 1f / MathF.Sqrt(variance + TensorOps.LayerNormEpsilon);

         var meanDxhat = 0f;
         var meanDxhatXhat = 0f;
         for (var j = 0; j < n; j++)
         {
            xhat[j] = (row[j] - mean) * inv;
            dxhat[j] = dy[i, j] * gain.Data[j];
            dGain.Data[j] += dy[i, j] * xhat[j];
            dBias.Data[j] += dy[i, j];
            meanDxhat += dxhat[j];
            meanDxhatXhat += dxhat[j] * xhat[j];
         }

         meanDxhat /= n;
         meanDxhatXhat /= n;
         for (var j = 0; j < n; j++)
         {
            dx[i, j] = inv * (dxhat[j] - meanDxhat - (xhat[j] * meanDxhatXhat));
         }
      }

      return dx;
   }

   /// <summary>
   /// Derivative of the tanh-approximation GELU, times the incoming gradient.
   /// </summary>
   private static Tensor GeluBackward(Tensor pre, Tensor dAct)
   {
      const float c = 0.7978845608028654f; // sqrt(2 / pi), as in TensorOps.Gelu
      var result = new Tensor(pre.Shape);
      for (var i = 0; i < pre.Length; i++)
      {
         var x = pre.Data[i];
         var tanh = MathF.Tanh(c * (x + (0.044715f * x * x * x)));
         var derivative = (0.5f * (1f + tanh)) + (0.5f * x * (1f - (tanh * tanh)) * c * (1f + (3f * 0.044715f * x * x)));
         result.Data[i] = dAct.Data[i] * derivative;
      }

      return result;
   }

   private static Tensor ColumnSums(Tensor a)
   {
      var sums = new Tensor([a.Cols]);
      for (var i = 0; i < a.Rows; i++)
      {
         for (var j = 0; j < a.Cols; j++)
         {
            sums.Data[j] += a[i, j];
         }
      }

      return sums;
   }

   private static void AddTo(Tensor target, Tensor source)
   {
      for (var i = 0; i < target.Length; i++)
      {
         target.Data[i] += source.Data[i];
      }
   }

   private static void PlaceColumns(Tensor target, Tensor part, int start)
   {
      for (var i = 0; i < part.Rows; i++)
      {
         for (var j = 0; j < part.Cols; j++)
         {
            target[i, start + j] = part[i, j];
         }
      }
   }
}
