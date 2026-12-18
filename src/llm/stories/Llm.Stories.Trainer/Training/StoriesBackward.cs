using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;

namespace Llm.Stories.Trainer.Training;

/// <summary>Hand-written backward pass of <see cref="StoriesTransformer"/>. After a forward pass it
/// computes the loss and the gradient of every parameter, from the output end back to the embeddings:
/// fused softmax and cross-entropy, the tied output layer, the final LayerNorm, then for each block
/// from the last to the first the feed-forward sub-layer, the second LayerNorm and its residual, the
/// attention output projection, per-head attention (softmax backward with the stored weights), Q, K
/// and V, the first LayerNorm and its residual, and finally the embedding scatter. It only reads the
/// stored activations. Work buffers belong to this object and are reused between calls.
/// <para>Determinism: matrix products sum each output value in a fixed order; attention runs one
/// (window, head) pair per task with disjoint outputs; every reduction across rows (bias, LayerNorm
/// and embedding gradients) is a single-threaded loop in row order. The result does not depend on the
/// number of threads.</para></summary>
public sealed class StoriesBackward
{
   private readonly IMatMul _matMul;
   private readonly int _threads;

   private int[] _targets = [];
   private float[] _dLogits = [];
   private float[] _dResidual = [];   // gradient of the residual stream at the current point
   private float[] _dMid = [];        // gradient at the input of the feed-forward sub-layer
   private float[] _dLn = [];         // gradient of a LayerNorm output / input scratch
   private float[] _dContext = [];
   private float[] _dQ = [];
   private float[] _dK = [];
   private float[] _dV = [];
   private float[] _dFfAct = [];
   private float[] _dFfPre = [];

   public StoriesBackward(IMatMul matMul, int? threads = null)
   {
      ArgumentNullException.ThrowIfNull(matMul);
      _matMul = matMul;
      _threads = Math.Max(1, threads ?? Environment.ProcessorCount);
   }

   /// <summary>Bytes of the work buffers allocated so far.</summary>
   public long WorkBytes =>
      4L * (_targets.Length + _dLogits.Length + _dResidual.Length + _dMid.Length + _dLn.Length + _dContext.Length
         + _dQ.Length + _dK.Length + _dV.Length + _dFfAct.Length + _dFfPre.Length);

   /// <summary>Runs the forward pass and then <see cref="Backward"/>. Returns the mean loss.</summary>
   public double LossAndGradients(StoriesTransformer model, StoriesWeights weights, ReadOnlySpan<int> tokens, ReadOnlySpan<int> targets,
      int batch, int positions, StoriesActivations act, StoriesGradients gradients)
   {
      model.Forward(weights, tokens, batch, positions, act);
      return Backward(weights, targets, act, gradients);
   }

   /// <summary>Loss and gradients for the forward pass that left its values in <paramref name="act"/>.
   /// <paramref name="targets"/> is the token to predict at every position (<c>batch x positions</c>
   /// values). The gradient buffer is zeroed first, so it holds exactly this batch's gradient.</summary>
   public double Backward(StoriesWeights weights, ReadOnlySpan<int> targets, StoriesActivations act, StoriesGradients gradients)
   {
      ArgumentNullException.ThrowIfNull(weights);
      ArgumentNullException.ThrowIfNull(act);
      ArgumentNullException.ThrowIfNull(gradients);

      var config = weights.Config;
      if (!config.Equals(act.Config) || !config.Equals(gradients.Config))
         throw new ArgumentException("Weights, activations and gradients must share one config.");
      if (act.Batch == 0)
         throw new InvalidOperationException("Run a forward pass first.");
      if (act.LastOnly)
         throw new InvalidOperationException("The last forward pass skipped the output layer for most positions and cannot be differentiated.");

      var n = act.Rows;
      var t = act.Positions;
      var d = config.DModel;
      var ff = config.FeedForward;
      var vocab = config.Vocab;
      if (targets.Length != n)
         throw new ArgumentException($"Expected {n} targets, got {targets.Length}.", nameof(targets));

      EnsureCapacity(act, config);
      gradients.Zero();

      var tokEmb = Memory(weights, StoriesNames.TokEmb);
      var dTokEmb = gradients.Get(StoriesNames.TokEmb);

      // 1. Fused softmax and cross-entropy: dLogits = (p - onehot) / N.
      targets.CopyTo(_targets);
      var loss = Ops.SoftmaxCrossEntropyParallel(act.Logits, _targets, n, vocab, _dLogits);

      // 2. Tied output layer: logits = x_final . tok_emb^T.
      //    d x_final = dLogits . tok_emb and d tok_emb += dLogits^T . x_final.
      _matMul.Multiply(_dLogits.AsMemory(0, n * vocab), tokEmb, _dLn.AsMemory(0, n * d), n, vocab, d);
      _matMul.MultiplyAT(_dLogits.AsMemory(0, n * vocab), act.LnfOut.AsMemory(0, n * d), GradMemory(gradients, StoriesNames.TokEmb),
         vocab, n, d, accumulate: true);

      // 3. Final LayerNorm, into the residual-stream gradient.
      Ops.LayerNormBackward(_dLn.AsSpan(0, n * d), act.Residual[config.Blocks].AsSpan(0, n * d), weights.Get(StoriesNames.LnFGain),
         act.LnfMean, act.LnfInvStd, _dResidual.AsSpan(0, n * d),
         gradients.Get(StoriesNames.LnFGain), gradients.Get(StoriesNames.LnFBias), n, d);

      // 4. Blocks, last to first. _dResidual is the gradient of the block's output stream.
      for (var b = config.Blocks - 1; b >= 0; b--)
      {
         var blk = act.Blocks[b];
         string Name(string part) => StoriesNames.Block(b, part);

         // Feed-forward: out = mid + gelu(ln2(mid) . w1 + b1) . w2 + b2.
         Ops.SumRowsInto(_dResidual.AsSpan(0, n * d), gradients.Get(Name("ffn.b2")), n, d);
         _matMul.MultiplyAT(blk.FfAct.AsMemory(0, n * ff), _dResidual.AsMemory(0, n * d), GradMemory(gradients, Name("ffn.w2")),
            ff, n, d, accumulate: true);
         _matMul.MultiplyBT(_dResidual.AsMemory(0, n * d), Memory(weights, Name("ffn.w2")), _dFfAct.AsMemory(0, n * ff), n, d, ff);
         Ops.GeluBackward(_dFfAct, blk.FfPre, _dFfPre, n * ff);
         Ops.SumRowsInto(_dFfPre.AsSpan(0, n * ff), gradients.Get(Name("ffn.b1")), n, ff);
         _matMul.MultiplyAT(blk.Ln2Out.AsMemory(0, n * d), _dFfPre.AsMemory(0, n * ff), GradMemory(gradients, Name("ffn.w1")),
            d, n, ff, accumulate: true);
         _matMul.MultiplyBT(_dFfPre.AsMemory(0, n * ff), Memory(weights, Name("ffn.w1")), _dLn.AsMemory(0, n * d), n, ff, d);

         // Second LayerNorm, then the residual: the gradient flows through the block and straight around it.
         Ops.LayerNormBackward(_dLn.AsSpan(0, n * d), blk.Mid.AsSpan(0, n * d), weights.Get(Name("ln2.gain")),
            blk.Ln2Mean, blk.Ln2InvStd, _dMid.AsSpan(0, n * d),
            gradients.Get(Name("ln2.gain")), gradients.Get(Name("ln2.bias")), n, d);
         Ops.Add(_dMid.AsSpan(0, n * d), _dResidual.AsSpan(0, n * d), _dMid.AsSpan(0, n * d));

         // Attention output projection: mid = x + context . wo.
         _matMul.MultiplyAT(blk.Context.AsMemory(0, n * d), _dMid.AsMemory(0, n * d), GradMemory(gradients, Name("attn.wo")),
            d, n, d, accumulate: true);
         _matMul.MultiplyBT(_dMid.AsMemory(0, n * d), Memory(weights, Name("attn.wo")), _dContext.AsMemory(0, n * d), n, d, d);

         // Per-head attention.
         Array.Clear(_dQ, 0, n * d);
         Array.Clear(_dK, 0, n * d);
         Array.Clear(_dV, 0, n * d);
         AttentionBackward(blk, act.Batch, t, config);

         // Q, K, V projections from the first LayerNorm output.
         _matMul.MultiplyAT(blk.Ln1Out.AsMemory(0, n * d), _dQ.AsMemory(0, n * d), GradMemory(gradients, Name("attn.wq")), d, n, d, accumulate: true);
         _matMul.MultiplyAT(blk.Ln1Out.AsMemory(0, n * d), _dK.AsMemory(0, n * d), GradMemory(gradients, Name("attn.wk")), d, n, d, accumulate: true);
         _matMul.MultiplyAT(blk.Ln1Out.AsMemory(0, n * d), _dV.AsMemory(0, n * d), GradMemory(gradients, Name("attn.wv")), d, n, d, accumulate: true);
         _matMul.MultiplyBT(_dQ.AsMemory(0, n * d), Memory(weights, Name("attn.wq")), _dLn.AsMemory(0, n * d), n, d, d);
         _matMul.MultiplyBT(_dK.AsMemory(0, n * d), Memory(weights, Name("attn.wk")), _dLn.AsMemory(0, n * d), n, d, d, accumulate: true);
         _matMul.MultiplyBT(_dV.AsMemory(0, n * d), Memory(weights, Name("attn.wv")), _dLn.AsMemory(0, n * d), n, d, d, accumulate: true);

         // First LayerNorm, then its residual: the gradient of this block's input stream.
         Ops.LayerNormBackward(_dLn.AsSpan(0, n * d), act.Residual[b].AsSpan(0, n * d), weights.Get(Name("ln1.gain")),
            blk.Ln1Mean, blk.Ln1InvStd, _dResidual.AsSpan(0, n * d),
            gradients.Get(Name("ln1.gain")), gradients.Get(Name("ln1.bias")), n, d);
         Ops.Add(_dResidual.AsSpan(0, n * d), _dMid.AsSpan(0, n * d), _dResidual.AsSpan(0, n * d));
      }

      // 5. Embedding scatter: token rows by token id, position rows by position.
      Ops.EmbedScatter(act.Tokens.AsSpan(0, n), _dResidual.AsSpan(0, n * d), dTokEmb, gradients.Get(StoriesNames.PosEmb), t, d);

      return loss;
   }

   private void AttentionBackward(StoriesActivations.BlockBuffers blk, int batch, int positions, StoriesConfig config)
   {
      var heads = config.Heads;
      var jobs = batch * heads;
      var work = (long)jobs * positions * positions * config.HeadSize;

      void Job(int job) => AttentionHeadBackward(blk, job / heads, job % heads, positions, config);

      if (_threads == 1 || jobs == 1 || work < 200_000)
      {
         for (var job = 0; job < jobs; job++)
            Job(job);
      }
      else
      {
         Parallel.For(0, jobs, new ParallelOptions { MaxDegreeOfParallelism = _threads }, Job);
      }
   }

   /// <summary>One (window, head): given dContext, the stored attention weights and Q, K, V, fills
   /// that head's columns of dQ, dK and dV. Masked positions (above the diagonal) get no gradient.</summary>
   private void AttentionHeadBackward(StoriesActivations.BlockBuffers blk, int window, int head, int positions, StoriesConfig config)
   {
      var d = config.DModel;
      var hs = config.HeadSize;
      var scale = 1f / MathF.Sqrt(hs);
      var cells = ((window * config.Heads) + head) * positions * positions;
      Span<float> dP = positions <= 512 ? stackalloc float[positions] : new float[positions];

      for (var i = 0; i < positions; i++)
      {
         var rowStart = (((window * positions) + i) * d) + (head * hs);
         var dCtx = _dContext.AsSpan(rowStart, hs);
         var q = blk.Q.AsSpan(rowStart, hs);
         var dQi = _dQ.AsSpan(rowStart, hs);
         var p = blk.Attention.AsSpan(cells + (i * positions), positions);

         // dP[j] = dContext_i . v_j, and the softmax-backward sum  sum_j p[j] * dP[j].
         var dot = 0f;
         for (var j = 0; j <= i; j++)
         {
            var colStart = (((window * positions) + j) * d) + (head * hs);
            dP[j] = Ops.Dot(dCtx, blk.V.AsSpan(colStart, hs));
            dot += p[j] * dP[j];
         }

         for (var j = 0; j <= i; j++)
         {
            var colStart = (((window * positions) + j) * d) + (head * hs);
            var dScore = p[j] * (dP[j] - dot) * scale;

            Ops.Axpy(p[j], dCtx, _dV.AsSpan(colStart, hs));                  // dV_j += p_ij * dContext_i
            Ops.Axpy(dScore, blk.K.AsSpan(colStart, hs), dQi);               // dQ_i += dScore * k_j
            Ops.Axpy(dScore, q, _dK.AsSpan(colStart, hs));                   // dK_j += dScore * q_i
         }
      }
   }

   private void EnsureCapacity(StoriesActivations act, StoriesConfig config)
   {
      var rows = act.MaxBatch * act.MaxPositions;
      var d = config.DModel;

      void Grow(ref float[] buffer, int size)
      {
         if (buffer.Length < size)
            buffer = new float[size];
      }

      if (_targets.Length < rows)
         _targets = new int[rows];
      Grow(ref _dLogits, rows * config.Vocab);
      Grow(ref _dResidual, rows * d);
      Grow(ref _dMid, rows * d);
      Grow(ref _dLn, rows * d);
      Grow(ref _dContext, rows * d);
      Grow(ref _dQ, rows * d);
      Grow(ref _dK, rows * d);
      Grow(ref _dV, rows * d);
      Grow(ref _dFfAct, rows * config.FeedForward);
      Grow(ref _dFfPre, rows * config.FeedForward);
   }

   private static ReadOnlyMemory<float> Memory(StoriesWeights weights, string name)
   {
      var tensor = weights.Spec.Find(name);
      return weights.Data.AsMemory(tensor.Offset, tensor.Count);
   }

   private static Memory<float> GradMemory(StoriesGradients gradients, string name)
   {
      var tensor = gradients.Spec.Find(name);
      return gradients.Data.AsMemory(tensor.Offset, tensor.Count);
   }
}
