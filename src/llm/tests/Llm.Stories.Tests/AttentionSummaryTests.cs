using Llm.Stories.Core.Analysis;

namespace Llm.Stories.Tests;

/// <summary>The rough label of an attention head (case 031).</summary>
public class AttentionSummaryTests
{
   private static float[] Matrix(int t, Func<int, int, float> cell)
   {
      var m = new float[t * t];
      for (var i = 0; i < t; i++)
         for (var j = 0; j <= i; j++)
            m[(i * t) + j] = cell(i, j);
      return m;
   }

   [Fact]
   public void AllWeightOnTheFirstTokenIsFirstToken()
   {
      var label = AttentionSummary.Label(Matrix(6, (i, j) => j == 0 ? 1f : 0f), 6);
      Assert.Equal(AttentionSummary.FirstToken, label.Code);
      Assert.Equal(1.0, label.MeanOnFirst, 1e-9);
      Assert.Equal("mostly attends to the first token", label.Description);
   }

   [Fact]
   public void AllWeightOnThePreviousTokenIsPreviousToken()
   {
      var label = AttentionSummary.Label(Matrix(6, (i, j) => i == 0 ? 1f : j == i - 1 ? 1f : 0f), 6);
      Assert.Equal(AttentionSummary.PreviousToken, label.Code);
      Assert.Equal(1.0, label.MeanOnPrevious, 1e-9);
   }

   [Fact]
   public void UniformRowsAreSpread()
   {
      var label = AttentionSummary.Label(Matrix(8, (i, j) => 1f / (i + 1)), 8);
      Assert.Equal(AttentionSummary.Spread, label.Code);
      Assert.True(label.MeanOnFirst < AttentionSummary.FirstTokenThreshold);
      Assert.True(label.MeanOnPrevious < AttentionSummary.PreviousTokenThreshold);
   }

   [Fact]
   public void ARowThatAttendsToItselfIsSpreadNotPrevious()
   {
      var label = AttentionSummary.Label(Matrix(6, (i, j) => j == i ? 1f : 0f), 6);
      Assert.Equal(AttentionSummary.Spread, label.Code);
   }

   [Fact]
   public void TheThresholdIsStrict()
   {
      // Exactly 0.5 on the first token in every row after the first is not "mostly".
      var half = Matrix(5, (i, j) => i == 0 ? 1f : j == 0 ? 0.5f : j == i ? 0.5f : 0f);
      Assert.Equal(AttentionSummary.Spread, AttentionSummary.Label(half, 5).Code);
   }

   [Theory]
   [InlineData(1)]
   [InlineData(2)]
   public void ShortTextsHaveNothingToJudgeForThePreviousTokenRule(int tokens)
   {
      var label = AttentionSummary.Label(Matrix(tokens, (i, j) => j == i ? 1f : 0f), tokens);
      Assert.NotEqual(AttentionSummary.PreviousToken, label.Code);
      Assert.Equal(0, label.MeanOnPrevious);
   }

   [Fact]
   public void AWrongSizeIsRefused()
   {
      Assert.Throws<ArgumentException>(() => AttentionSummary.Label(new float[10], 3));
   }

   [Fact]
   public void TheRuleTextNamesBothThresholds()
   {
      Assert.Contains("first-token", AttentionSummary.RuleText, StringComparison.Ordinal);
      Assert.Contains("previous-token", AttentionSummary.RuleText, StringComparison.Ordinal);
      Assert.Contains("50%", AttentionSummary.RuleText, StringComparison.Ordinal);
   }
}
