using Llm.Stories.Core.Analysis;

namespace Llm.Stories.Tests;

/// <summary>The ranges added to the copy check in case 030: which characters of the text lie inside a passage found in the slice.</summary>
public class CopyCheckRangesTests
{
   private const string Copied = "the little dog ran to the park and played with a ball all day long";
   private const string Slice = "Once upon a time. " + Copied + ". Then it was night. The end.";

   [Fact]
   public void ACopiedPassageInTheMiddleGivesOneRangeWithItsStartAndLength()
   {
      var text = "zzzz," + Copied + ",qqqq";
      var result = CopyCheck.Run(text, Slice, 20);

      var range = Assert.Single(result.CopiedRanges);
      Assert.Equal(5, range.Start);
      Assert.Equal(Copied.Length, range.Length);
      Assert.Equal(Copied, text.Substring(range.Start, range.Length));
      Assert.Equal(Copied.Length, result.LongestPassage);
   }

   [Fact]
   public void TextWithoutACopyHasNoRanges()
   {
      var result = CopyCheck.Run("A completely different story about a robot who painted the moon.", Slice, 20);
      Assert.Empty(result.CopiedRanges);
      Assert.Equal(0, result.MatchingWindows);
   }

   [Fact]
   public void PassagesThatOverlapOrTouchAreMerged()
   {
      // Two pieces of the slice that overlap in the text: "the little dog ran to the park" and "to the park and played".
      var text = "the little dog ran to the park and played with a ball";
      var result = CopyCheck.Run(text, Slice, 10);
      var range = Assert.Single(result.CopiedRanges);
      Assert.Equal(0, range.Start);
      Assert.Equal(text.Length, range.Length);
   }

   [Fact]
   public void TwoSeparatePassagesGiveTwoSortedRanges()
   {
      var text = "Once upon a time. XXXXXXXXXXXXXXXXXXXX Then it was night. The end.";
      var result = CopyCheck.Run(text, Slice, 12);
      Assert.Equal(2, result.CopiedRanges.Count);
      Assert.True(result.CopiedRanges[0].Start < result.CopiedRanges[1].Start);
      Assert.True(result.CopiedRanges[0].Start + result.CopiedRanges[0].Length < result.CopiedRanges[1].Start);
      Assert.Equal("Once upon a time. ", text.Substring(result.CopiedRanges[0].Start, result.CopiedRanges[0].Length));
   }

   [Fact]
   public void ARangeNeverReachesPastTheText()
   {
      foreach (var text in new[] { Copied, "x" + Copied, Copied + "y", Slice })
      {
         var result = CopyCheck.Run(text, Slice, 15);
         Assert.All(result.CopiedRanges, r =>
         {
            Assert.True(r.Start >= 0 && r.Length > 0);
            Assert.True(r.Start + r.Length <= text.Length);
         });
         Assert.Equal(result.CopiedRanges.OrderBy(r => r.Start), result.CopiedRanges);
      }
   }

   [Fact]
   public void RangesCountUtf16UnitsSoAnEmojiBeforeACopyShiftsTheStartByTwo()
   {
      var text = "😀" + "," + Copied;
      var result = CopyCheck.Run(text, Slice, 20);
      var range = Assert.Single(result.CopiedRanges);
      Assert.Equal(3, range.Start); // the emoji is two code units, then the comma
      Assert.Equal(Copied, text.Substring(range.Start, range.Length));
   }

   [Fact]
   public void SearchingTheSameTextTwiceGivesTheSameRanges()
   {
      var text = "zz " + Copied + " yy";
      Assert.Equal(CopyCheck.Run(text, Slice, 20).CopiedRanges, CopyCheck.Run(text, Slice, 20).CopiedRanges);
   }

   [Fact]
   public void ACancelledSearchStops()
   {
      using var cts = new CancellationTokenSource();
      cts.Cancel();
      Assert.Throws<OperationCanceledException>(() => CopyCheck.Run(Copied, Slice, 10, cts.Token));
   }
}
