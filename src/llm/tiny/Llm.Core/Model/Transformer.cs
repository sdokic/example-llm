using Llm.Core.Tensors;

namespace Llm.Core.Model;

/// <summary>
/// The tiny decoder-only transformer: learned positions,
/// one pre-LayerNorm block with causal multi-head attention and a
/// feed-forward network, a final LayerNorm, and tied input/output embeddings.
/// This is the only implementation of the model math.
/// </summary>
public sealed class Transformer
{
   private readonly ModelWeights _w;

   public Transformer(ModelWeights weights)
   {
      ArgumentNullException.ThrowIfNull(weights);
      _w = weights;
   }

   public ModelConfig Config => _w.Config;

   /// <summary>
   /// Runs the model. When <paramref name="trace"/> is given, every intermediate value is recorded in it.
   /// The token is checked between stages (before each head, the feed-forward and the output) and throws
   /// <see cref="OperationCanceledException"/>. It never changes a value.
   /// </summary>
   public ForwardResult Forward(IReadOnlyList<int> tokens, ForwardTrace? trace = null, ForwardOptions? options = null, CancellationToken cancellationToken = default)
   {
      cancellationToken.ThrowIfCancellationRequested();
      ArgumentNullException.ThrowIfNull(tokens);
      var cfg = Config;
      var ablated = options?.AblatedHeads ?? ForwardOptions.Default.AblatedHeads;
      foreach (var head in ablated)
      {
         if (head < 0 || head >= cfg.Heads)
         {
            throw new ArgumentOutOfRangeException(nameof(options), head, $"Head {head} does not exist; the model has {cfg.Heads} heads (0 to {cfg.Heads - 1}).");
         }
      }

      if (tokens.Count == 0)
      {
         throw new ArgumentException("At least one token is needed.", nameof(tokens));
      }

      if (tokens.Count > cfg.ContextLength)
      {
         throw new ArgumentException($"{tokens.Count} tokens exceed the context length of {cfg.ContextLength}.", nameof(tokens));
      }

      var t = tokens.Count;
      if (trace is not null)
      {
         trace.Tokens = [.. tokens];
      }

      // Embeddings
      var tokEmb = TensorOps.GatherRows(_w.Get(ParamNames.TokEmb), tokens);
      var posEmb = TensorOps.GatherRows(_w.Get(ParamNames.PosEmb), Enumerable.Range(0, t).ToArray());
      var x = TensorOps.Add(tokEmb, posEmb);
      trace?.Record("tok_embedding", tokEmb);
      trace?.Record("pos_embedding", posEmb);
      trace?.Record("embedding_sum", x);

      cancellationToken.ThrowIfCancellationRequested();

      // Attention sub-layer
      var ln1 = TensorOps.LayerNorm(x, _w.Get(ParamNames.Ln1Gain), _w.Get(ParamNames.Ln1Bias));
      trace?.Record("block0.ln1", ln1);

      var q = TensorOps.MatMul(ln1, _w.Get(ParamNames.Wq));
      var k = TensorOps.MatMul(ln1, _w.Get(ParamNames.Wk));
      var v = TensorOps.MatMul(ln1, _w.Get(ParamNames.Wv));
      trace?.Record("block0.attn.q", q);
      trace?.Record("block0.attn.k", k);
      trace?.Record("block0.attn.v", v);

      var hs = cfg.HeadSize;
      var scale = 1f / MathF.Sqrt(hs);
      var headOutputs = new List<Tensor>(cfg.Heads);
      for (var h = 0; h < cfg.Heads; h++)
      {
         cancellationToken.ThrowIfCancellationRequested();
         var prefix = $"block0.attn.head{h}.";
         var qh = TensorOps.SliceColumns(q, h * hs, hs);
         var kh = TensorOps.SliceColumns(k, h * hs, hs);
         var vh = TensorOps.SliceColumns(v, h * hs, hs);
         var scores = TensorOps.Scale(TensorOps.MatMul(qh, TensorOps.Transpose(kh)), scale);
         var masked = TensorOps.CausalMask(scores);
         var weights = TensorOps.Softmax(masked);
         var output = TensorOps.MatMul(weights, vh);
         if (ablated.Contains(h))
         {
            output = new Tensor(output.Shape); // zeros: this head adds nothing
         }

         trace?.Record(prefix + "q", qh);
         trace?.Record(prefix + "k", kh);
         trace?.Record(prefix + "v", vh);
         trace?.Record(prefix + "scores", scores);
         trace?.Record(prefix + "masked_scores", masked);
         trace?.Record(prefix + "weights", weights);
         trace?.Record(prefix + "output", output);
         headOutputs.Add(output);
      }

      var concat = TensorOps.ConcatColumns(headOutputs);
      var attnOut = TensorOps.MatMul(concat, _w.Get(ParamNames.Wo));
      var resid1 = TensorOps.Add(x, attnOut);
      trace?.Record("block0.attn.concat", concat);
      trace?.Record("block0.attn.out", attnOut);
      trace?.Record("block0.resid1", resid1);

      cancellationToken.ThrowIfCancellationRequested();

      // Feed-forward sub-layer
      var ln2 = TensorOps.LayerNorm(resid1, _w.Get(ParamNames.Ln2Gain), _w.Get(ParamNames.Ln2Bias));
      var pre = TensorOps.AddBias(TensorOps.MatMul(ln2, _w.Get(ParamNames.W1)), _w.Get(ParamNames.B1));
      var act = TensorOps.Gelu(pre);
      var ffnOut = TensorOps.AddBias(TensorOps.MatMul(act, _w.Get(ParamNames.W2)), _w.Get(ParamNames.B2));
      var resid2 = TensorOps.Add(resid1, ffnOut);
      trace?.Record("block0.ln2", ln2);
      trace?.Record("block0.ffn.pre", pre);
      trace?.Record("block0.ffn.act", act);
      trace?.Record("block0.ffn.out", ffnOut);
      trace?.Record("block0.resid2", resid2);

      cancellationToken.ThrowIfCancellationRequested();

      // Output: final LayerNorm, then the tied embedding matrix as the output projection
      var lnF = TensorOps.LayerNorm(resid2, _w.Get(ParamNames.LnFGain), _w.Get(ParamNames.LnFBias));
      var logits = TensorOps.MatMul(lnF, TensorOps.Transpose(_w.Get(ParamNames.TokEmb)));
      var probabilities = TensorOps.Softmax(logits);
      trace?.Record("ln_f", lnF);
      trace?.Record("logits", logits);
      trace?.Record("probabilities", probabilities);

      return new ForwardResult(logits, probabilities);
   }
}
