using Llm.Core.Model;
using Llm.Core.Tokenization;

namespace Llm.Api.Model;

/// <summary>Holds the loaded model for the lifetime of the app. Loading fails with a clear message on a bad weights file.</summary>
public sealed class ModelService
{
    public const string WeightsNote = "These weights were trained on a small toy grammar (sentences like \"the cat ran.\"), so generated text is only plausible in that narrow domain.";

    public ModelService(ModelConfig config, ITokenizer tokenizer, ModelWeights weights)
    {
        Config = config;
        Tokenizer = tokenizer;
        Weights = weights;
        Transformer = new Transformer(weights);
    }

    public ModelConfig Config { get; }

    public ITokenizer Tokenizer { get; }

    public ModelWeights Weights { get; }

    public Transformer Transformer { get; }

    public static ModelService Load(string weightsPath, ModelConfig config, ITokenizer tokenizer)
    {
        if (!File.Exists(weightsPath))
        {
            throw new FileNotFoundException(
                $"Weights file not found at '{weightsPath}'. Create it with: dotnet run --project src/llm/tiny/Llm.Trainer -- init-weights --seed 42 --out data/weights.json");
        }

        try
        {
            return new ModelService(config, tokenizer, ModelWeights.FromJson(config, File.ReadAllText(weightsPath)));
        }
        catch (Exception e) when (e is InvalidDataException or System.Text.Json.JsonException)
        {
            throw new InvalidDataException($"Weights file '{weightsPath}' does not match the model config: {e.Message}", e);
        }
    }

    /// <summary>Uses <c>Model:WeightsPath</c> if set, otherwise finds <c>data/weights.json</c> in a parent folder of the app.</summary>
    public static string ResolveWeightsPath(string? configured, string contentRoot)
    {
        if (!string.IsNullOrWhiteSpace(configured))
        {
            return Path.GetFullPath(configured, contentRoot);
        }

        for (var dir = new DirectoryInfo(contentRoot); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "data", "weights.json");
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        return Path.Combine(contentRoot, "data", "weights.json");
    }
}
