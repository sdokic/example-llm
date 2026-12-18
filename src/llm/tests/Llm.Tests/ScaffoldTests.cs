using Llm.Core;

namespace Llm.Tests;

public class ScaffoldTests
{
    [Fact]
    public void CoreIsReferenced() => Assert.Equal("tiny-llm", ModelInfo.Name);
}
