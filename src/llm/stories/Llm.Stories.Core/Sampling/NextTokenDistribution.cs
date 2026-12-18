namespace Llm.Stories.Core.Sampling;

/// <summary>One listed token of a next-token distribution. <see cref="Probability"/> is over the whole
/// vocabulary after temperature; <see cref="SampledProbability"/> is what the draw uses after top-k and
/// renormalization (0 for a token top-k excluded).</summary>
public sealed record NextTokenCandidate(int TokenId, double Probability, bool KeptByTopK, double SampledProbability);

/// <summary>What the model thinks comes next: the most likely tokens, the probability of all the others,
/// and how undecided the distribution is. <see cref="EntropyBits"/> is the entropy (log base 2) of the
/// distribution the draw uses, after temperature and top-k. <see cref="KeptCount"/> is how many tokens
/// top-k leaves in play.</summary>
public sealed record NextTokenDistribution(IReadOnlyList<NextTokenCandidate> Candidates, double OtherProbability, double EntropyBits, int KeptCount)
{
   /// <summary>Describes the distribution of the next token from its logits. Uses the rule of the sampler:
   /// temperature, then the <paramref name="topK"/> highest logits (ties to the lower id; 0 means no limit).
   /// Never touches a random generator.</summary>
   public static NextTokenDistribution Describe(float[] logits, float temperature, int topK, int topCandidates)
   {
      ArgumentNullException.ThrowIfNull(logits);
      if (!(temperature > 0) || !float.IsFinite(temperature))
         throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "Temperature must be above 0.");
      if (topK < 0)
         throw new ArgumentOutOfRangeException(nameof(topK), topK, "Top-k must be 0 (no limit) or more.");
      if (topCandidates < 0)
         throw new ArgumentOutOfRangeException(nameof(topCandidates), topCandidates, "Candidates must be 0 or more.");

      var vocab = logits.Length;
      var keep = topK is 0 || topK >= vocab ? vocab : topK;

      var max = float.NegativeInfinity;
      foreach (var v in logits)
         max = MathF.Max(max, v);

      var exps = new double[vocab];
      var sum = 0.0;
      for (var i = 0; i < vocab; i++)
      {
         exps[i] = Math.Exp((logits[i] - max) / (double)temperature);
         sum += exps[i];
      }

      var ranked = Rank(logits);

      var keptSum = 0.0;
      for (var r = 0; r < keep; r++)
         keptSum += exps[ranked[r]];

      // Entropy of the kept, renormalized distribution.
      var entropy = 0.0;
      for (var r = 0; r < keep; r++)
      {
         var p = exps[ranked[r]] / keptSum;
         if (p > 0)
            entropy -= p * Math.Log2(p);
      }

      var count = Math.Min(topCandidates, vocab);
      var list = new NextTokenCandidate[count];
      var listed = 0.0;
      for (var r = 0; r < count; r++)
      {
         var id = ranked[r];
         var p = exps[id] / sum;
         listed += p;
         list[r] = new NextTokenCandidate(id, p, r < keep, r < keep ? exps[id] / keptSum : 0);
      }

      return new NextTokenDistribution(list, Math.Max(0, 1 - listed), entropy, keep);
   }

   /// <summary>Token ids from most to least likely: logit descending, id ascending on ties (the order top-k uses).</summary>
   internal static int[] Rank(float[] logits)
   {
      var ranked = new int[logits.Length];
      for (var i = 0; i < ranked.Length; i++)
         ranked[i] = i;
      Array.Sort(ranked, (a, b) =>
      {
         var byValue = logits[b].CompareTo(logits[a]);
         return byValue != 0 ? byValue : a.CompareTo(b);
      });
      return ranked;
   }
}
