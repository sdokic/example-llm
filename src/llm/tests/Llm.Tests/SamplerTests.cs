using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Core.Tokenization;

namespace Llm.Tests;

public class SamplerTests
{
    private static readonly CharTokenizer Tok = new();
    private static readonly Transformer Model = new(ModelWeights.CreateRandom(ModelConfig.Default, 42));

    private static string Run(string prompt, int steps, float temperature, int topK, long seed) =>
        string.Concat(Sampler.Generate(Model, Tok, prompt, steps, temperature, topK, seed).Select(s => s.Text));

    [Fact]
    public void RandomIsDeterministicForASeed()
    {
        var a = new DeterministicRandom(5);
        var b = new DeterministicRandom(5);
        var c = new DeterministicRandom(6);
        Assert.Equal(Enumerable.Range(0, 10).Select(_ => a.NextUInt64()), Enumerable.Range(0, 10).Select(_ => b.NextUInt64()));
        Assert.NotEqual(new DeterministicRandom(5).NextUInt64(), c.NextUInt64());
    }

    [Fact]
    public void RandomKnownValueForSeedZero() =>
        Assert.Equal(0xE220A8397B1DCDAFUL, new DeterministicRandom(0).NextUInt64()); // published SplitMix64 reference value

    [Fact]
    public void NextDoubleStaysInUnitInterval()
    {
        var r = new DeterministicRandom(1);
        for (var i = 0; i < 1000; i++)
        {
            var v = r.NextDouble();
            Assert.InRange(v, 0.0, 0.9999999999999999);
        }
    }

    [Fact]
    public void SameSeedGivesSameText() => Assert.Equal(Run("the ", 20, 1f, 0, 7), Run("the ", 20, 1f, 0, 7));

    [Fact]
    public void DifferentSeedsGiveDifferentText() => Assert.NotEqual(Run("the ", 30, 1.5f, 0, 1), Run("the ", 30, 1.5f, 0, 2));

    [Fact]
    public void TemperatureZeroIsArgmaxAndIgnoresTheSeed()
    {
        Assert.Equal(Run("the ", 20, 0f, 0, 1), Run("the ", 20, 0f, 0, 999));
        var step = Sampler.Generate(Model, Tok, "the ", 1, 0f, 0, 1).Single();
        var logits = Model.Forward(Tok.Encode("the ")).Logits.Row(3).ToArray();
        Assert.Equal(Array.IndexOf(logits, logits.Max()), step.Token);
    }

    [Fact]
    public void TopKOneIsArgmax() => Assert.Equal(Run("the ", 20, 0f, 0, 1), Run("the ", 20, 1f, 1, 3));

    [Fact]
    public void TopKKeepsOnlyTheKBestTokens()
    {
        float[] logits = [1f, 5f, 3f, 4f, 2f];
        var d = Sampler.Distribution(logits, 1f, 2);
        Assert.Equal(1f, d.Sum(), 1e-6f);
        Assert.Equal(0f, d[0]);
        Assert.Equal(0f, d[2]);
        Assert.Equal(0f, d[4]);
        Assert.True(d[1] > d[3] && d[3] > 0f);
    }

    [Fact]
    public void TopKTiesAreBrokenByLowerTokenId()
    {
        var d = Sampler.Distribution([2f, 2f, 2f], 1f, 1);
        Assert.Equal([1f, 0f, 0f], d);
    }

    [Fact]
    public void HigherTemperatureFlattensTheDistribution()
    {
        float[] logits = [1f, 2f, 3f];
        Assert.True(Sampler.Distribution(logits, 2f, 0)[2] < Sampler.Distribution(logits, 0.5f, 0)[2]);
    }

    [Fact]
    public void SampleFollowsTheDistribution()
    {
        var rng = new DeterministicRandom(11);
        var counts = new int[3];
        for (var i = 0; i < 4000; i++)
        {
            counts[Sampler.Sample([0.7f, 0f, 0.3f], rng)]++;
        }

        Assert.Equal(0, counts[1]);
        Assert.InRange(counts[0], 2600, 3000);
    }

    [Fact]
    public void GenerationUsesASlidingWindowOnceThePromptFillsTheContext()
    {
        var steps = Sampler.Generate(Model, Tok, "abcdefghijklmnop", 3, 1f, 0, 1).ToList(); // 16 chars = full context
        Assert.Equal([0, 1, 2], steps.Select(s => s.ContextStart));
        Assert.All(steps, s => Assert.Equal(28, s.Probabilities.Length));
    }

    [Fact]
    public void EmptyPromptIsRejected() =>
        Assert.Throws<ArgumentException>(() => Sampler.Generate(Model, Tok, "", 1, 1f, 0, 1));

    [Fact]
    public void CancelledTokenStopsBeforeAnotherStepIsComputed()
    {
        using var cts = new CancellationTokenSource();
        using var steps = Sampler.Generate(Model, Tok, "the ", 5, 1f, 0, 1, cts.Token).GetEnumerator();
        Assert.True(steps.MoveNext());
        cts.Cancel();
        Assert.Throws<OperationCanceledException>(() => steps.MoveNext());
    }

    [Fact]
    public void ACancellationTokenDoesNotChangeTheSampledText() =>
        Assert.Equal(
            Run("the ", 20, 0.9f, 0, 4),
            string.Concat(Sampler.Generate(Model, Tok, "the ", 20, 0.9f, 0, 4, CancellationToken.None).Select(s => s.Text)));
}
