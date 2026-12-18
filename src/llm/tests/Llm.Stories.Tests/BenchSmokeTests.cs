namespace Llm.Stories.Tests;

public class BenchSmokeTests
{
   [Fact]
   public void TinyBenchPrintsARowPerImplementationAndReturnsZero()
   {
      var (code, output, error) = ScaffoldTests.Run(
         "bench", "--rows", "32", "--d-model", "16", "--vocab", "40", "--context", "16",
         "--repeats", "1", "--threads", "2", "--reference", "--no-candidates");

      Assert.True(code == 0, error);
      Assert.Contains("GFLOPS", output);
      Assert.Contains("tokens/s", output);
      Assert.Contains("cores (logical)", output);
      Assert.Contains("Peak working set", output);

      var lines = output.Split('\n');
      Assert.Contains(lines, l => l.Contains("reference") && l.Contains("32x16x16"));
      Assert.Contains(lines, l => l.Contains("managed") && l.Contains("32x16x16"));
      Assert.Contains(lines, l => l.StartsWith("custom") && l.Contains("managed"));
   }

   [Fact]
   public void CandidateParameterCountsAreComputedFromShapes()
   {
      var shapes = Llm.Stories.Trainer.Benchmark.ConfigCandidates.All;
      Assert.Equal(3, shapes.Count);
      // small: 2 blocks, d 64, ff 256, T 128, vocab 2048.
      // embeddings 2048*64 + positions 128*64 + final LN 128; block = 256 + 12480 + 4160 + 16640 + 16448.
      long block = 4 * 64 + (3 * 64 * 64 + 3 * 64) + (64 * 64 + 64) + (64 * 256 + 256) + (256 * 64 + 64);
      Assert.Equal(2048L * 64 + 128 * 64 + 2 * block + 128, shapes[0].Parameters);
      Assert.True(shapes[0].Parameters < shapes[1].Parameters && shapes[1].Parameters < shapes[2].Parameters);
   }
}
