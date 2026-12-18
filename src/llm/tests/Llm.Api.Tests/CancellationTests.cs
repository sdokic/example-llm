using Llm.Api.Model;
using Llm.Core.Model;
using Llm.Core.Tokenization;

namespace Llm.Api.Tests;

/// <summary>Case 011: forward and experiment work stops when the request is cancelled.</summary>
public sealed class CancellationTests
{
    private static ModelService Service() =>
        new(ModelConfig.Default, new CharTokenizer(), ModelWeights.CreateRandom(ModelConfig.Default, seed: 7));

    [Fact]
    public void TracedForwardThrowsBeforeWorkWhenAlreadyCancelled()
    {
        var m = Service();
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.Throws<OperationCanceledException>(
            () => TracedForward.Run(m, m.Transformer, m.Tokenizer.Encode("hello."), cancellationToken: cts.Token));
    }

    [Fact]
    public void TracedForwardWithoutCancellationStillReturnsTheTrace()
    {
        var m = Service();
        var response = TracedForward.Run(m, m.Transformer, m.Tokenizer.Encode("hello."), cancellationToken: CancellationToken.None);
        Assert.Equal(6, response.Tokens.Length);
        Assert.NotEmpty(response.Trace);
    }
}
