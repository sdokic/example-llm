using Llm.Core.Model;
using Llm.Core.Tensors;
using Llm.Core.Tokenization;

namespace Llm.Core.Sampling;

public static class Sampler
{
   /// <summary>
   /// The distribution to sample from. Temperature 0 (or less) or top-k 1 gives a one-hot argmax.
   /// A top-k of 0 or at least
   /// the vocabulary size keeps every token. Ties are broken by lower token id.
   /// </summary>
   public static float[] Distribution(ReadOnlySpan<float> logits, float temperature, int topK)
   {
      var n = logits.Length;
      var order = Enumerable.Range(0, n).ToArray();
      var copy = logits.ToArray();
      Array.Sort(order, (a, b) =>
      {
         var c = copy[b].CompareTo(copy[a]);
         return c != 0 ? c : a.CompareTo(b);
      });

      var result = new float[n];
      if (temperature <= 0f || topK == 1)
      {
         result[order[0]] = 1f;
         return result;
      }

      var keep = topK <= 0 || topK >= n ? n : topK;
      var kept = new float[keep];
      for (var i = 0; i < keep; i++)
      {
         kept[i] = copy[order[i]] / temperature;
      }

      var probs = TensorOps.Softmax(kept);
      for (var i = 0; i < keep; i++)
      {
         result[order[i]] = probs[i];
      }

      return result;
   }

   /// <summary>Draws a token id from a distribution using one random number.</summary>
   public static int Sample(ReadOnlySpan<float> distribution, DeterministicRandom rng)
   {
      var r = (float)rng.NextDouble();
      var cumulative = 0f;
      var last = 0;
      for (var i = 0; i < distribution.Length; i++)
      {
         if (distribution[i] <= 0f)
         {
            continue;
         }

         last = i;
         cumulative += distribution[i];
         if (r < cumulative)
         {
            return i;
         }
      }

      return last; // rounding: r was at or above the summed probabilities
   }

   /// <summary>
   /// Generates <paramref name="steps"/> tokens after the prompt, lazily, one result per step.
   /// Each step feeds the last    /// <c>context</c> tokens to the model. The same seed and inputs always give the same output.
   /// </summary>
   public static IEnumerable<GenerationStep> Generate(
       Transformer model, ITokenizer tokenizer, string prompt, int steps, float temperature, int topK, long seed,
       CancellationToken cancellationToken = default)
   {
      ArgumentNullException.ThrowIfNull(model);
      ArgumentNullException.ThrowIfNull(tokenizer);
      ArgumentOutOfRangeException.ThrowIfNegative(steps);
      var tokens = tokenizer.Encode(prompt).ToList();
      if (tokens.Count == 0)
      {
         throw new ArgumentException("The prompt must not be empty.", nameof(prompt));
      }

      return GenerateCore(model, tokenizer, tokens, steps, temperature, topK, new DeterministicRandom(seed), cancellationToken);
   }

   private static IEnumerable<GenerationStep> GenerateCore(
       Transformer model, ITokenizer tokenizer, List<int> tokens, int steps, float temperature, int topK, DeterministicRandom rng,
       CancellationToken cancellationToken)
   {
      var context = model.Config.ContextLength;
      for (var step = 0; step < steps; step++)
      {
         // Checked before the step is computed, so a cancelled run does no further sampling.
         cancellationToken.ThrowIfCancellationRequested();
         var start = Math.Max(0, tokens.Count - context);
         var window = tokens.GetRange(start, tokens.Count - start);
         var result = model.Forward(window, cancellationToken: cancellationToken);
         var distribution = Distribution(result.Logits.Row(window.Count - 1), temperature, topK);
         var token = Sample(distribution, rng);
         tokens.Add(token);
         yield return new GenerationStep(token, tokenizer.TokenText(token), distribution, start);
      }
   }
}
