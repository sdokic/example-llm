using Llm.Stories.Core.Linear;

namespace Llm.Stories.Core.Model;

/// <summary>Forward pass of the stories model over a batch of windows, as one
/// <c>[batch x positions, d_model]</c> matrix per tensor so every linear layer is one
/// <see cref="IMatMul"/> call. Pre-LayerNorm blocks, learned positions, causal multi-head attention
/// without biases, GELU feed-forward with biases, a final LayerNorm and a tied output layer.
/// Everything the backward pass needs is left in the <see cref="StoriesActivations"/> buffer.</summary>
public sealed class StoriesTransformer
{
   private readonly IMatMul _matMul;
   private readonly int _threads;

   public StoriesTransformer(IMatMul matMul, int? threads = null)
   {
      ArgumentNullException.ThrowIfNull(matMul);
      _matMul = matMul;
      _threads = Math.Max(1, threads ?? Environment.ProcessorCount);
   }

   public IMatMul MatMul => _matMul;

   /// <summary>Runs the model on <paramref name="batch"/> windows of <paramref name="positions"/> tokens
   /// (window after window; positions <c>0..positions-1</c>). Returns the logits: one row per token,
   /// or one row per window (its last position) when <paramref name="lastOnly"/> is true, which skips
   /// the large <c>[T, vocabulary]</c> product during generation.</summary>
   public ReadOnlySpan<float> Forward(StoriesWeights weights, ReadOnlySpan<int> tokens, int batch, int positions,
      StoriesActivations act, bool lastOnly = false)
   {
      ArgumentNullException.ThrowIfNull(weights);
      ArgumentNullException.ThrowIfNull(act);
      var config = weights.Config;
      if (!config.Equals(act.Config))
         throw new ArgumentException("The activation buffer was made for another config.", nameof(act));
      if (batch < 1 || batch > act.MaxBatch)
         throw new ArgumentOutOfRangeException(nameof(batch), batch, $"Batch must be 1 to {act.MaxBatch}.");
      if (positions < 1 || positions > act.MaxPositions)
         throw new ArgumentOutOfRangeException(nameof(positions), positions, $"Positions must be 1 to {act.MaxPositions} (the context length is {config.Context}).");
      if (tokens.Length != batch * positions)
         throw new ArgumentException($"Expected {batch} x {positions} = {batch * positions} tokens, got {tokens.Length}.", nameof(tokens));

      for (var i = 0; i < tokens.Length; i++)
         if ((uint)tokens[i] >= (uint)config.Vocab)
            throw new ArgumentOutOfRangeException(nameof(tokens), tokens[i], $"Token {i} is outside the vocabulary of {config.Vocab}.");

      var n = batch * positions;
      var d = config.DModel;
      var ff = config.FeedForward;

      tokens.CopyTo(act.Tokens);
      act.Batch = batch;
      act.Positions = positions;
      act.LastOnly = lastOnly;

      Ops.EmbedGather(tokens, weights.Get(StoriesNames.TokEmb), weights.Get(StoriesNames.PosEmb),
         act.Residual[0].AsSpan(0, n * d), positions, d);

      for (var b = 0; b < config.Blocks; b++)
      {
         var blk = act.Blocks[b];
         var resid = act.Residual[b];

         Ops.LayerNormForward(resid, Tensor(weights, b, "ln1.gain"), Tensor(weights, b, "ln1.bias"),
            blk.Ln1Out, blk.Ln1Mean, blk.Ln1InvStd, n, d);

         Linear(blk.Ln1Out, weights, b, "attn.wq", blk.Q, n, d, d);
         Linear(blk.Ln1Out, weights, b, "attn.wk", blk.K, n, d, d);
         Linear(blk.Ln1Out, weights, b, "attn.wv", blk.V, n, d, d);

         Attention(blk, batch, positions, config);

         Linear(blk.Context, weights, b, "attn.wo", blk.Mid, n, d, d);
         Ops.Add(blk.Mid.AsSpan(0, n * d), resid.AsSpan(0, n * d), blk.Mid.AsSpan(0, n * d));

         Ops.LayerNormForward(blk.Mid, Tensor(weights, b, "ln2.gain"), Tensor(weights, b, "ln2.bias"),
            blk.Ln2Out, blk.Ln2Mean, blk.Ln2InvStd, n, d);

         Linear(blk.Ln2Out, weights, b, "ffn.w1", blk.FfPre, n, d, ff);
         Ops.AddBias(blk.FfPre.AsSpan(0, n * ff), Tensor(weights, b, "ffn.b1"), n, ff);
         Ops.GeluForward(blk.FfPre, blk.FfAct, n * ff);

         var next = act.Residual[b + 1];
         Linear(blk.FfAct, weights, b, "ffn.w2", next, n, ff, d);
         Ops.AddBias(next.AsSpan(0, n * d), Tensor(weights, b, "ffn.b2"), n, d);
         Ops.Add(next.AsSpan(0, n * d), blk.Mid.AsSpan(0, n * d), next.AsSpan(0, n * d));
      }

      Ops.LayerNormForward(act.Residual[config.Blocks], weights.Get(StoriesNames.LnFGain), weights.Get(StoriesNames.LnFBias),
         act.LnfOut, act.LnfMean, act.LnfInvStd, n, d);

      var tokEmb = weights.Spec.Find(StoriesNames.TokEmb);
      var tokEmbMemory = weights.Data.AsMemory(tokEmb.Offset, tokEmb.Count);

      if (lastOnly)
      {
         for (var w = 0; w < batch; w++)
            act.LnfOut.AsSpan(((w * positions) + positions - 1) * d, d).CopyTo(act.LastRows.AsSpan(w * d, d));

         _matMul.MultiplyBT(act.LastRows.AsMemory(0, batch * d), tokEmbMemory, act.Logits.AsMemory(0, batch * config.Vocab),
            batch, d, config.Vocab);
         return act.Logits.AsSpan(0, batch * config.Vocab);
      }

      _matMul.MultiplyBT(act.LnfOut.AsMemory(0, n * d), tokEmbMemory, act.Logits.AsMemory(0, n * config.Vocab),
         n, d, config.Vocab);
      return act.Logits.AsSpan(0, n * config.Vocab);
   }

   /// <summary>Mean cross-entropy over every predicted position: <c>-(1/N) * sum log p[target]</c>.
   /// <paramref name="targets"/> holds the token to predict at each row of <paramref name="logits"/>.</summary>
   public static double Loss(ReadOnlySpan<float> logits, ReadOnlySpan<int> targets, int vocab) =>
      Ops.SoftmaxCrossEntropy(logits, targets, targets.Length, vocab, []);

   private static ReadOnlySpan<float> Tensor(StoriesWeights weights, int block, string part) =>
      weights.Get(StoriesNames.Block(block, part));

   private void Linear(float[] input, StoriesWeights weights, int block, string part, float[] output, int rows, int k, int n)
   {
      var tensor = weights.Spec.Find(StoriesNames.Block(block, part));
      _matMul.Multiply(input.AsMemory(0, rows * k), weights.Data.AsMemory(tensor.Offset, tensor.Count), output.AsMemory(0, rows * n), rows, k, n);
   }

   /// <summary>Causal attention for every window and head. Each (window, head) pair writes its own
   /// slice of the output, so running them on several threads never changes a value.</summary>
   private void Attention(StoriesActivations.BlockBuffers blk, int batch, int positions, StoriesConfig config)
   {
      var heads = config.Heads;
      var jobs = batch * heads;
      var work = (long)jobs * positions * positions * config.HeadSize;

      void Job(int job) => AttentionHead(blk, job / heads, job % heads, positions, config);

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

   private static void AttentionHead(StoriesActivations.BlockBuffers blk, int window, int head, int positions, StoriesConfig config)
   {
      var d = config.DModel;
      var hs = config.HeadSize;
      var scale = 1f / MathF.Sqrt(hs);
      var cells = ((window * config.Heads) + head) * positions * positions;

      for (var i = 0; i < positions; i++)
      {
         var q = blk.Q.AsSpan((((window * positions) + i) * d) + (head * hs), hs);
         var row = blk.Attention.AsSpan(cells + (i * positions), positions);

         // Scores for positions 0..i; the masked positions would be -1e9 and softmax to exactly 0.
         var max = float.NegativeInfinity;
         for (var j = 0; j <= i; j++)
         {
            var k = blk.K.AsSpan((((window * positions) + j) * d) + (head * hs), hs);
            row[j] = Ops.Dot(q, k) * scale;
            max = MathF.Max(max, row[j]);
         }

         var sum = 0f;
         for (var j = 0; j <= i; j++)
         {
            row[j] = MathF.Exp(row[j] - max);
            sum += row[j];
         }

         for (var j = 0; j <= i; j++)
            row[j] /= sum;
         row[(i + 1)..].Clear();

         var context = blk.Context.AsSpan((((window * positions) + i) * d) + (head * hs), hs);
         context.Clear();
         for (var j = 0; j <= i; j++)
            Ops.Axpy(row[j], blk.V.AsSpan((((window * positions) + j) * d) + (head * hs), hs), context);
      }
   }
}
