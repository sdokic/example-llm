using Llm.Core.Model;
using Llm.Trainer;
using Llm.Trainer.Corpus;

namespace Llm.Tests.Training;

public sealed class CliTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "llm-cli-" + Guid.NewGuid().ToString("N"));

    public CliTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string P(string name) => Path.Combine(_dir, name);

    private static (int Code, string Out, string Err) Run(params string[] args)
    {
        var output = new StringWriter();
        var error = new StringWriter();
        var code = Cli.Run(args, output, error);
        return (code, output.ToString(), error.ToString());
    }

    private string MakeCorpusFile()
    {
        var path = P("corpus.txt");
        Assert.Equal(0, Run("make-corpus", "--seed", "42", "--out", path).Code);
        return path;
    }

    [Fact]
    public void Without_arguments_the_usage_is_printed_and_the_code_is_zero()
    {
        var (code, output, _) = Run();

        Assert.Equal(0, code);
        Assert.Contains("init-weights", output);
        Assert.Contains("make-corpus", output);
        Assert.Contains("train", output);
    }

    [Fact]
    public void An_unknown_command_fails_and_prints_the_usage()
    {
        var (code, _, error) = Run("fly");

        Assert.Equal(1, code);
        Assert.Contains("Unknown command 'fly'", error);
    }

    [Fact]
    public void Init_weights_still_writes_seeded_random_weights()
    {
        var path = P("init.json");

        var (code, output, _) = Run("init-weights", "--seed", "42", "--out", path);

        Assert.Equal(0, code);
        Assert.Contains("untrained", output);
        var expected = ModelWeights.CreateRandom(ModelConfig.Default, 42).ToJson();
        Assert.Equal(expected, File.ReadAllText(path));
    }

    [Fact]
    public void Make_corpus_writes_every_sentence_once_and_is_repeatable()
    {
        var first = P("a.txt");
        var second = P("b.txt");

        Assert.Equal(0, Run("make-corpus", "--seed", "7", "--out", first).Code);
        Assert.Equal(0, Run("make-corpus", "--seed", "7", "--out", second).Code);

        Assert.Equal(File.ReadAllText(first), File.ReadAllText(second));
        var lines = File.ReadAllLines(first);
        Assert.Equal(ToyGrammar.Generate(7), lines);
        Assert.All(lines, line => Assert.Equal(-1, TrainingFixtures.Tokenizer.FindUnsupported(line)));
    }

    [Fact]
    public void Train_writes_loadable_weights_and_prints_the_losses_and_a_sample()
    {
        var corpus = MakeCorpusFile();
        var weightsPath = P("trained.json");

        var (code, output, error) = Run(
            "train", "--seed", "42", "--steps", "30", "--log-every", "10", "--corpus", corpus, "--out", weightsPath);

        Assert.Equal(0, code);
        Assert.Equal("", error);
        Assert.Contains("1004 parameters", output);
        Assert.Contains("step     10", output);
        Assert.Contains("step     30", output);
        Assert.Contains("validation loss", output);
        Assert.Contains("Sample (prompt \"the \"", output);
        Assert.Contains("Grammar check:", output);
        var weights = ModelWeights.FromJson(ModelConfig.Default, File.ReadAllText(weightsPath));
        Assert.Equal(1004, weights.Spec.TotalCount);
    }

    [Fact]
    public void The_same_train_command_gives_the_same_file()
    {
        var corpus = MakeCorpusFile();
        var a = P("a.json");
        var b = P("b.json");

        Assert.Equal(0, Run("train", "--steps", "15", "--log-every", "15", "--corpus", corpus, "--out", a).Code);
        Assert.Equal(0, Run("train", "--steps", "15", "--log-every", "15", "--corpus", corpus, "--out", b).Code);

        Assert.Equal(File.ReadAllText(a), File.ReadAllText(b));
    }

    [Fact]
    public void A_missing_corpus_fails_clearly_and_writes_nothing()
    {
        var weightsPath = P("w.json");

        var (code, _, error) = Run("train", "--corpus", P("nope.txt"), "--out", weightsPath);

        Assert.Equal(1, code);
        Assert.Contains("Corpus file not found", error);
        Assert.False(File.Exists(weightsPath));
    }

    [Fact]
    public void A_corpus_character_outside_the_vocabulary_fails_naming_it()
    {
        var corpus = P("bad.txt");
        File.WriteAllLines(corpus, ["the cat ran.", "the dog, sat."]);
        var weightsPath = P("w.json");

        var (code, _, error) = Run("train", "--corpus", corpus, "--out", weightsPath);

        Assert.Equal(1, code);
        Assert.Contains("line 2", error);
        Assert.Contains("','", error);
        Assert.False(File.Exists(weightsPath));
    }

    [Fact]
    public void A_corpus_too_small_for_a_window_fails_clearly()
    {
        var corpus = P("tiny.txt");
        File.WriteAllLines(corpus, ["a cat ran.", "a dog sat."]);

        var (code, _, error) = Run("train", "--corpus", corpus, "--out", P("w.json"));

        Assert.Equal(1, code);
        Assert.Contains("too small", error);
    }

    [Theory]
    [InlineData("--steps", "0")]
    [InlineData("--steps", "abc")]
    [InlineData("--batch", "0")]
    [InlineData("--log-every", "0")]
    [InlineData("--lr", "0")]
    [InlineData("--lr", "-1")]
    [InlineData("--lr", "NaN")]
    [InlineData("--clip", "0")]
    [InlineData("--seed", "1.5")]
    [InlineData("--any-start", "2")]
    public void Bad_numbers_fail_with_a_message_and_write_nothing(string name, string value)
    {
        var corpus = MakeCorpusFile();
        var weightsPath = P("w.json");

        var (code, _, error) = Run("train", name, value, "--corpus", corpus, "--out", weightsPath);

        Assert.Equal(1, code);
        Assert.NotEmpty(error);
        Assert.Contains(name, error);
        Assert.False(File.Exists(weightsPath));
    }

    [Theory]
    [InlineData("--steps")]
    [InlineData("--nope", "1")]
    public void An_incomplete_or_unknown_argument_fails(params string[] extra)
    {
        var (code, _, error) = Run(["train", .. extra]);

        Assert.Equal(1, code);
        Assert.Contains("Unknown or incomplete argument", error);
    }

    [Fact]
    public void A_diverging_run_exits_non_zero_and_leaves_an_existing_output_file_alone()
    {
        var corpus = MakeCorpusFile();
        var weightsPath = P("keep.json");
        File.WriteAllText(weightsPath, "precious");

        var (code, _, error) = Run(
            "train", "--steps", "20", "--lr", "1e30", "--log-every", "20", "--corpus", corpus, "--out", weightsPath);

        Assert.Equal(1, code);
        Assert.Contains("No weights were written", error);
        Assert.Equal("precious", File.ReadAllText(weightsPath));
    }
}
