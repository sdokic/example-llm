using Llm.Api.Endpoints;
using Llm.Api.Hubs;
using Llm.Api.Model;
using Llm.Api.Training;
using Llm.Core.Model;
using Llm.Core.Tokenization;

var builder = WebApplication.CreateBuilder(args);

// Built lazily from configuration so tests can point it at their own weights file, then resolved at startup to fail fast.
builder.Services.AddSingleton(sp =>
{
    var env = sp.GetRequiredService<IHostEnvironment>();
    var path = ModelService.ResolveWeightsPath(sp.GetRequiredService<IConfiguration>()["Model:WeightsPath"], env.ContentRootPath);
    return ModelService.Load(path, ModelConfig.Default, new CharTokenizer());
});
builder.Services.AddSingleton<GenerationSource>(Llm.Core.Sampling.Sampler.Generate);
builder.Services.AddSingleton<TrainingSession>();
builder.Services.AddSignalR();
builder.Services.AddProblemDetails();
builder.Services.AddOpenApi();

var app = builder.Build();
_ = app.Services.GetRequiredService<ModelService>();

app.UseExceptionHandler();
app.UseStatusCodePages();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
}

app.MapGet("/", () => "Llm.Api").ExcludeFromDescription();
app.MapModelEndpoints();
app.MapForwardEndpoints();
app.MapGenerateEndpoints();
app.MapExperimentEndpoints();
app.MapBackwardEndpoints();

app.MapHub<TrainingHub>("/hubs/training");

app.Run();

/// <summary>Lets the integration tests host the app.</summary>
public partial class Program;
