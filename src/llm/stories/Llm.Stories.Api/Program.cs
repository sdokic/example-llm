using Llm.Stories.Api.Endpoints;
using Llm.Stories.Api.Model;

var builder = WebApplication.CreateBuilder(args);

// The model is loaded once, at startup. A missing or mismatched file is not fatal: the service records the
// problems, /api/stories/status reports them and the model endpoints answer 503.
builder.Services.AddSingleton(sp =>
{
   var env = sp.GetRequiredService<IHostEnvironment>();
   var configuration = sp.GetRequiredService<IConfiguration>();
   return new StoriesModelService(
      StoriesModelService.ResolvePath(configuration["Stories:TokenizerPath"], env.ContentRootPath, "tokenizer.json"),
      StoriesModelService.ResolvePath(configuration["Stories:WeightsPath"], env.ContentRootPath, "weights.bin"),
      configuration.GetValue<bool>("Stories:ManagedMultiply"));
});
builder.Services.AddSingleton(sp => new StoriesFiles(sp.GetRequiredService<IConfiguration>(), sp.GetRequiredService<IHostEnvironment>().ContentRootPath));
builder.Services.AddSingleton<SliceCache>();
builder.Services.AddProblemDetails();
builder.Services.AddOpenApi();

var app = builder.Build();
var model = app.Services.GetRequiredService<StoriesModelService>();
if (model.Available)
   app.Logger.LogInformation("Stories model loaded: {Parameters:N0} parameters, tokenizer {Identity}.", model.Loaded!.Spec.Total, model.Loaded.Tokenizer.Identity);
else
   app.Logger.LogWarning("Stories model not available: {Problems}. See /api/stories/status.", string.Join(" ", model.Problems.Select(p => p.Message)));

app.UseExceptionHandler();
app.UseStatusCodePages();

if (app.Environment.IsDevelopment())
   app.MapOpenApi();

app.MapGet("/", () => "Llm.Stories.Api").ExcludeFromDescription();
app.MapModelEndpoints();
app.MapTokenizerEndpoints();
app.MapGenerateEndpoints();
app.MapNextEndpoints();
app.MapDecodeEndpoint();
app.MapTrainingEndpoints();
app.MapAttentionEndpoints();

app.Run();

/// <summary>Lets the integration tests host the app.</summary>
public partial class Program;
