using Llm.Core.Training;
using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Trainer.Corpus;
using Llm.Trainer.Training;

namespace Llm.Tests.Training;

/// <summary>
/// The only tests that read the committed files in <c>data/</c>, on purpose: they check that the corpus matches its documented
/// command and that <c>weights.json</c> really is a trained model. All other tests use fixtures or seeded temporary weights.
/// </summary>
public class CommittedDataTests
{
    private static string DataFile(string name)
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "data", name);
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        throw new FileNotFoundException($"data/{name} was not found above {AppContext.BaseDirectory}.");
    }

    [Fact]
    public void The_committed_corpus_is_what_make_corpus_with_seed_42_writes()
    {
        var lines = File.ReadAllLines(DataFile("corpus.txt"));

        Assert.Equal(ToyGrammar.Generate(42), lines);
        Assert.All(lines, line => Assert.Equal(-1, TrainingFixtures.Tokenizer.FindUnsupported(line)));
    }

    [Fact]
    public void The_committed_weights_are_a_trained_model()
    {
        var config = ModelConfig.Default;
        var weights = ModelWeights.FromJson(config, File.ReadAllText(DataFile("weights.json")));
        var tokenizer = TrainingFixtures.Tokenizer;
        var (training, validation) = CorpusData.FromSentences(File.ReadAllLines(DataFile("corpus.txt")), tokenizer).Split(0.1, tokenizer);
        var windowLength = config.ContextLength + 1;

        Assert.Equal(ParameterSpec.For(config).TotalCount, weights.Spec.TotalCount);

        // data/README.md records 0.44 on validation. A uniform guess is ln 28 = 3.33 and untrained weights are about as bad.
        Assert.True(Backward.Loss(weights, validation.Windows(windowLength)) < 0.6, "Validation loss is not that of the trained model.");
        Assert.True(Backward.Loss(weights, training.Windows(windowLength)) < 0.6, "Training loss is not that of the trained model.");
    }

    [Fact]
    public void The_trained_model_writes_sentences_of_the_grammar()
    {
        var weights = ModelWeights.FromJson(ModelConfig.Default, File.ReadAllText(DataFile("weights.json")));
        var tokenizer = TrainingFixtures.Tokenizer;
        var model = new Transformer(weights);

        // Same sampling as the train command's grammar check: prompt "the ", temperature 0.7, top-k 5, seed 42, 600 characters.
        var text = string.Concat(Sampler.Generate(model, tokenizer, "the ", 600, 0.7f, 5, 42).Select(s => s.Text));
        var firstSentence = "the " + text[..(text.IndexOf('.') + 1)];
        var (valid, total) = ToyGrammar.CountSentences(text[(text.IndexOf('.') + 1)..]);

        Assert.True(ToyGrammar.IsSentence(firstSentence), $"The first sentence is not in the grammar: '{firstSentence}'");
        Assert.True(total >= 20, "Too few sentences to judge.");
        Assert.True(valid >= 0.8 * total, $"Only {valid} of {total} generated sentences belong to the grammar.");
    }
}
