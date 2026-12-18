namespace Llm.Stories.Core.Analysis;

/// <summary>A stretch of the checked text that also occurs in the slice. <see cref="Start"/> and
/// <see cref="Length"/> count UTF-16 code units, the same unit as a JavaScript string index (an emoji takes two).</summary>
public sealed record CopiedRange(int Start, int Length);

/// <param name="Windows">How many windows the text has.</param>
/// <param name="MatchingWindows">How many of them occur in the slice.</param>
/// <param name="LongestPassage">Longest stretch found by extending a match as far as both texts agree.</param>
/// <param name="CopiedRanges">Merged, sorted ranges of the text that lie inside a passage found in the slice.</param>
public sealed record CopyCheckResult(int Windows, int MatchingWindows, int LongestPassage, string LongestPassageText, IReadOnlyList<CopiedRange> CopiedRanges);

/// <summary>Checks a generated text against the training slice for copied passages. Every
/// <c>windowChars</c>-character window of the text is searched in the slice; each match is then extended
/// as far as the two texts agree. A hit does not mean anything failed: it is information about how much of
/// the output is memorized.</summary>
public static class CopyCheck
{
   public const int DefaultWindowChars = 40;

   public static CopyCheckResult Run(string text, string slice, int windowChars = DefaultWindowChars, CancellationToken cancellation = default)
   {
      ArgumentNullException.ThrowIfNull(text);
      ArgumentNullException.ThrowIfNull(slice);
      if (windowChars < 1)
         throw new ArgumentOutOfRangeException(nameof(windowChars), windowChars, "The window must be at least 1 character.");

      var windows = Math.Max(0, text.Length - windowChars + 1);
      var matching = 0;
      var longest = 0;
      var longestText = string.Empty;

      // The end (exclusive) of the farthest passage found so far, and the raw ranges to merge afterwards.
      var ranges = new List<(int Start, int End)>();

      for (var i = 0; i < windows; i++)
      {
         cancellation.ThrowIfCancellationRequested();
         var window = text.AsSpan(i, windowChars);
         var found = false;
         var longestHere = 0;

         // Every occurrence in the slice, extended as far as both texts agree.
         var from = 0;
         while (from <= slice.Length - windowChars)
         {
            var at = slice.AsSpan(from).IndexOf(window, StringComparison.Ordinal);
            if (at < 0)
               break;

            found = true;
            var position = from + at;
            var length = windowChars;
            while (i + length < text.Length && position + length < slice.Length && text[i + length] == slice[position + length])
               length++;

            longestHere = Math.Max(longestHere, length);
            if (length > longest)
            {
               longest = length;
               longestText = text.Substring(i, length);
            }

            from = position + 1;
         }

         if (found)
         {
            matching++;
            ranges.Add((i, i + longestHere));
         }
      }

      return new CopyCheckResult(windows, matching, longest, longestText, Merge(ranges));
   }

   /// <summary>Sorted, merged ranges. Ranges that touch or overlap become one.</summary>
   private static List<CopiedRange> Merge(List<(int Start, int End)> ranges)
   {
      var merged = new List<CopiedRange>();
      if (ranges.Count == 0)
         return merged;

      // Ranges arrive in order of start, so one pass is enough.
      var start = ranges[0].Start;
      var end = ranges[0].End;
      foreach (var (s, e) in ranges.Skip(1))
      {
         if (s <= end)
         {
            end = Math.Max(end, e);
         }
         else
         {
            merged.Add(new CopiedRange(start, end - start));
            start = s;
            end = e;
         }
      }

      merged.Add(new CopiedRange(start, end - start));
      return merged;
   }
}
