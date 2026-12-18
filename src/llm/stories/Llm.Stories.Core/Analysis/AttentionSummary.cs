namespace Llm.Stories.Core.Analysis;

/// <summary>One word of the rough label of an attention head, with a sentence for a screen.</summary>
public sealed record HeadLabel(string Code, string Description, double MeanOnFirst, double MeanOnPrevious);

/// <summary>A rough, honest summary of what an attention head does, from its weights alone. It is a
/// convenience for reading the screen, not an interpretability claim: heads of a small model are often hard
/// to interpret. The rule: if on average the rows put more than <see cref="FirstTokenThreshold"/> of their weight on
/// position 0 the head "mostly attends to the first token"; else if they put more than
/// <see cref="PreviousTokenThreshold"/> on the position just before them, "mostly the previous token"; else "spread".</summary>
public static class AttentionSummary
{
   public const double FirstTokenThreshold = 0.5;
   public const double PreviousTokenThreshold = 0.5;

   public const string FirstToken = "first-token";
   public const string PreviousToken = "previous-token";
   public const string Spread = "spread";

   /// <summary>The rule in words, for the screen to print next to the labels.</summary>
   public static string RuleText =>
      $"first-token: on average more than {FirstTokenThreshold:P0} of a row's weight is on the first token (rows 1 and later); " +
      $"previous-token: otherwise, more than {PreviousTokenThreshold:P0} is on the token just before (rows 2 and later); spread: neither.";

   /// <summary>Labels a head from its <c>[tokens, tokens]</c> matrix (row-major). With fewer than 2 tokens there is
   /// nothing to judge and the head is <see cref="Spread"/>; the previous-token rule needs at least 3 tokens.</summary>
   public static HeadLabel Label(ReadOnlySpan<float> matrix, int tokens)
   {
      if (matrix.Length != tokens * tokens)
         throw new ArgumentException($"A {tokens} x {tokens} matrix has {tokens * tokens} values, got {matrix.Length}.", nameof(matrix));

      var first = 0.0;
      for (var i = 1; i < tokens; i++)
         first += matrix[(i * tokens) + 0];
      first = tokens > 1 ? first / (tokens - 1) : 0;

      var previous = 0.0;
      for (var i = 2; i < tokens; i++)
         previous += matrix[(i * tokens) + (i - 1)];
      previous = tokens > 2 ? previous / (tokens - 2) : 0;

      if (first > FirstTokenThreshold)
         return new HeadLabel(FirstToken, "mostly attends to the first token", first, previous);
      if (previous > PreviousTokenThreshold)
         return new HeadLabel(PreviousToken, "mostly attends to the previous token", first, previous);
      return new HeadLabel(Spread, "spread over several tokens", first, previous);
   }
}
