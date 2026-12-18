using System.Globalization;
using System.Text;

namespace Llm.Stories.Core.Tokenization;

/// <summary>Cuts text into pieces; BPE merges never cross a piece boundary. The rule follows
/// GPT-2's idea without a regular-expression engine, and it decides what the model sees, so
/// changing it changes every token file and weight file.
/// <list type="bullet">
/// <item>A run of letters (marks stay with their letter), with at most one leading space.</item>
/// <item>A run of digits, with at most one leading space.</item>
/// <item>A run of other visible characters (punctuation, symbols, emoji), with at most one leading space.</item>
/// <item>A run of whitespace. When a space ends the run and a word follows, that last space is left
/// for the word, so <c>"a\n\nthe"</c> gives <c>"a"</c>, <c>"\n\n"</c>, <c>"the"</c> and
/// <c>"a  the"</c> gives <c>"a"</c>, <c>" "</c>, <c>" the"</c>.</item>
/// <item>The literal <see cref="EndMarker"/> is a piece of its own and ends the run before it.</item>
/// </list>
/// Characters are read as Unicode scalar values, so a surrogate pair is never split.</summary>
public static class PieceSplitter
{
   public const string EndMarker = "<|endoftext|>";

   public static List<string> Split(string text)
   {
      ArgumentNullException.ThrowIfNull(text);
      var pieces = new List<string>();
      foreach (var (start, length) in SplitRanges(text))
         pieces.Add(text.Substring(start, length));
      return pieces;
   }

   /// <summary>The pieces as (start, length) ranges of <paramref name="text"/>. They cover the text
   /// exactly, in order, with no gaps.</summary>
   public static List<(int Start, int Length)> SplitRanges(string text)
   {
      ArgumentNullException.ThrowIfNull(text);
      var ranges = new List<(int, int)>();
      var n = text.Length;
      var i = 0;

      while (i < n)
      {
         if (IsMarkerAt(text, i))
         {
            ranges.Add((i, EndMarker.Length));
            i += EndMarker.Length;
            continue;
         }

         var kind = KindAt(text, i, out _);
         if (kind != Kind.Space)
         {
            var end = RunEnd(text, i, kind);
            ranges.Add((i, end - i));
            i = end;
            continue;
         }

         var j = i;
         while (j < n && KindAt(text, j, out var len) == Kind.Space)
            j += len;

         if (j == n || IsMarkerAt(text, j))
         {
            ranges.Add((i, j - i));
            i = j;
         }
         else if (text[j - 1] == ' ' && j - 1 > i)
         {
            // The last space belongs to the word that follows.
            ranges.Add((i, j - 1 - i));
            i = j - 1;
         }
         else if (text[j - 1] == ' ')
         {
            // A single space before a word: leading space plus the run.
            var end = RunEnd(text, j, KindAt(text, j, out _));
            ranges.Add((i, end - i));
            i = end;
         }
         else
         {
            ranges.Add((i, j - i));
            i = j;
         }
      }

      return ranges;
   }

   public static bool IsMarkerAt(string text, int index) =>
      text[index] == '<' && string.CompareOrdinal(text, index, EndMarker, 0, EndMarker.Length) == 0;

   private enum Kind { Letter, Digit, Space, Other }

   private static Kind KindAt(string text, int index, out int length)
   {
      if (!Rune.TryGetRuneAt(text, index, out var rune))
      {
         // A lone surrogate: not valid text, kept as one unit of the "other" kind.
         length = 1;
         return Kind.Other;
      }

      length = rune.Utf16SequenceLength;
      if (Rune.IsLetter(rune) || IsMark(rune))
         return Kind.Letter;
      if (Rune.IsDigit(rune))
         return Kind.Digit;
      return Rune.IsWhiteSpace(rune) ? Kind.Space : Kind.Other;
   }

   private static bool IsMark(Rune rune) =>
      Rune.GetUnicodeCategory(rune) is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark;

   /// <summary>End of the run of <paramref name="kind"/> that starts at <paramref name="start"/>,
   /// or at a leading space followed by that run, never extending into an end marker.</summary>
   private static int RunEnd(string text, int start, Kind kind)
   {
      var i = start;
      if (text[i] == ' ')
         i++;

      while (i < text.Length && !IsMarkerAt(text, i) && KindAt(text, i, out var len) == kind)
         i += len;

      return i;
   }
}
