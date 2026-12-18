using Llm.Stories.Core;
using Llm.Stories.Trainer;

namespace Llm.Stories.Tests;

public class ScaffoldTests
{
   [Fact]
   public void CoreIsReferenced() => Assert.Equal("tiny-stories-llm", StoriesInfo.Name);

   [Fact]
   public void StoriesCoreDoesNotReferenceTheTinyModel()
   {
      var references = typeof(StoriesInfo).Assembly.GetReferencedAssemblies().Select(a => a.Name);
      Assert.DoesNotContain("Llm.Core", references);
   }

   [Fact]
   public void UnknownCommandReturnsNonZeroAndAMessage()
   {
      var (code, _, error) = Run("frobnicate");
      Assert.NotEqual(0, code);
      Assert.Contains("Unknown command 'frobnicate'", error);
   }

   [Fact]
   public void NoArgumentsPrintUsage()
   {
      var (code, output, _) = Run();
      Assert.Equal(0, code);
      Assert.Contains("bench", output);
   }

   [Theory]
   [InlineData("bench", "--rows")]
   [InlineData("bench", "--rows", "abc")]
   [InlineData("bench", "--rows", "-4")]
   [InlineData("bench", "--rows", "0")]
   [InlineData("bench", "--repeats", "0")]
   [InlineData("bench", "--bogus")]
   [InlineData("bench", "--rows", "100", "--context", "64", "--no-candidates")]
   public void BadBenchArgumentsReturnNonZeroAndAMessage(params string[] args)
   {
      var (code, _, error) = Run(args);
      Assert.NotEqual(0, code);
      Assert.False(string.IsNullOrWhiteSpace(error));
   }

   internal static (int Code, string Output, string Error) Run(params string[] args)
   {
      var output = new StringWriter();
      var error = new StringWriter();
      var code = Cli.Run(args, output, error);
      return (code, output.ToString(), error.ToString());
   }
}
