using Llm.Core.Model;

namespace Llm.Tests;

/// <summary>Case 011: a cancelled token stops the forward pass between stages and never changes a value.</summary>
public class ForwardCancellationTests
{
    private static readonly Transformer Model = new(ModelWeights.CreateRandom(ModelConfig.Default, 42));
    private static readonly int[] Tokens = [7, 4, 11, 11, 14, 26, 22];

    [Fact]
    public void AnAlreadyCancelledTokenStopsBeforeAnyWork()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var trace = new ForwardTrace();
        Assert.Throws<OperationCanceledException>(() => Model.Forward(Tokens, trace, null, cts.Token));
        Assert.Empty(trace.Entries);
    }

    [Fact]
    public void ALiveTokenGivesExactlyTheSameValuesAsNoToken()
    {
        using var cts = new CancellationTokenSource();
        var plain = new ForwardTrace();
        var withToken = new ForwardTrace();
        var a = Model.Forward(Tokens, plain);
        var b = Model.Forward(Tokens, withToken, null, cts.Token);
        Assert.Equal(a.Probabilities.Data, b.Probabilities.Data);
        Assert.Equal(plain.Entries.Select(e => e.Key), withToken.Entries.Select(e => e.Key));
        foreach (var (x, y) in plain.Entries.Zip(withToken.Entries))
        {
            Assert.Equal(x.Value.Data, y.Value.Data);
        }
    }
}
