using Microsoft.Extensions.Configuration;
using Llm.Api.Training;
using Llm.Core.Model;
using Llm.Trainer.Corpus;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.Logging;

namespace Llm.Api.Tests;

/// <summary>Hosts the API in memory with seeded random weights written to a temp file, so tests never depend on the trained values.</summary>
public sealed class ApiFactory : WebApplicationFactory<Program>
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "llm-api-tests-" + Guid.NewGuid().ToString("N"));

    public ApiFactory()
    {
        Directory.CreateDirectory(_directory);
        WeightsPath = Path.Combine(_directory, "weights.json");
        Weights = ModelWeights.CreateRandom(ModelConfig.Default, seed: 7);
        File.WriteAllText(WeightsPath, Weights.ToJson());
        CorpusPath = Path.Combine(_directory, "corpus.txt");
        File.WriteAllText(CorpusPath, string.Join('\n', ToyGrammar.Generate(42)) + "\n");
    }

    /// <summary>A corpus of grammar sentences, so training tests never depend on data/corpus.txt.</summary>
    public string CorpusPath { get; }

    /// <summary>A host on the same files whose training function is replaced, for blocking or failing runs.</summary>
    public WebApplicationFactory<Program> WithTrainRun(TrainRun run) =>
        WithWebHostBuilder(b => b.ConfigureServices(services => services.AddSingleton(run)));

    public string WeightsPath { get; }

    /// <summary>The same weights the API loads, for comparing API output with a direct <c>Llm.Core</c> run.</summary>
    public ModelWeights Weights { get; }

    /// <summary>A factory that points the API at the given weights file instead.</summary>
    public static WebApplicationFactory<Program> WithWeightsPath(string path) =>
        new ApiFactory().WithWebHostBuilder(b => b.ConfigureAppConfiguration((_, c) =>
            c.AddInMemoryCollection(new Dictionary<string, string?> { ["Model:WeightsPath"] = path })));

    protected override void ConfigureWebHost(IWebHostBuilder builder)
    {
        // The default Windows Event Log provider requires OS write permissions. If it throws while
        // SignalR reports an error, the client can receive a successful stream completion instead.
        builder.ConfigureLogging(logging =>
        {
            logging.ClearProviders();
            logging.AddConsole();
        });
        builder.ConfigureAppConfiguration((_, c) =>
            c.AddInMemoryCollection(new Dictionary<string, string?> { ["Model:WeightsPath"] = WeightsPath, ["Training:CorpusPath"] = CorpusPath }));
    }

    protected override void Dispose(bool disposing)
    {
        base.Dispose(disposing);
        if (disposing && Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }
}
