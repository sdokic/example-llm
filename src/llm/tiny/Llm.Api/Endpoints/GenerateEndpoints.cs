using System.Text;
using System.Text.Json;
using Llm.Api.Contracts;
using Llm.Api.Model;
using Llm.Core.Sampling;

namespace Llm.Api.Endpoints;

public static class GenerateEndpoints
{
    public const string NdJson = "application/x-ndjson";
    public const int MaxSteps = RequestLimits.MaxGenerateSteps;
    public const float MaxTemperature = RequestLimits.MaxTemperature;

    public static void MapGenerateEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapPost("/api/generate", (GenerateRequest request, ModelService m, GenerationSource source, ILoggerFactory loggers, CancellationToken ct) =>
            {
                var errors = new Dictionary<string, string[]>();
                var prompt = request.Prompt;
                if (string.IsNullOrEmpty(prompt))
                {
                    errors["prompt"] = ["Prompt must not be empty."];
                }
                else
                {
                    var bad = m.Tokenizer.FindUnsupported(prompt);
                    if (bad >= 0)
                    {
                        errors["prompt"] = [$"Character '{prompt[bad]}' at index {bad} is not in the vocabulary (a-z, space, period)."];
                    }
                    else if (prompt.Length > m.Config.ContextLength)
                    {
                        errors["prompt"] = [$"Prompt has {prompt.Length} characters but the context length is {m.Config.ContextLength}."];
                    }
                }

                var temperature = request.Temperature ?? RequestLimits.DefaultTemperature;
                if (!(temperature >= 0f && temperature <= MaxTemperature))
                {
                    errors["temperature"] = [$"Temperature must be between 0 and {MaxTemperature}."];
                }

                var topK = request.TopK ?? 0;
                if (topK < 0 || topK > m.Config.VocabSize)
                {
                    errors["topK"] = [$"Top-k must be between 1 and {m.Config.VocabSize}, or omitted for no limit."];
                }

                var steps = request.Steps ?? RequestLimits.DefaultGenerateSteps;
                if (steps < 1 || steps > MaxSteps)
                {
                    errors["steps"] = [$"Steps must be between 1 and {MaxSteps}."];
                }

                var version = request.StreamVersion ?? 1;
                if (version is not (1 or 2))
                {
                    errors["streamVersion"] = ["Stream version must be 1 (steps only) or 2 (started, step and completed or error records)."];
                }

                if (errors.Count > 0)
                {
                    return Validation.Problems(errors);
                }

                var seed = request.Seed ?? RequestLimits.DefaultGenerateSeed;
                var generated = source(m.Transformer, m.Tokenizer, prompt!, steps, temperature, topK, seed, ct);
                if (version == 1)
                {
                    return Results.Stream(async stream =>
                    {
                        var i = 0;
                        foreach (var step in generated)
                        {
                            ct.ThrowIfCancellationRequested();
                            await WriteLineAsync(stream, new GenerateStepDto(i++, step.Token, step.Text, step.Probabilities, step.ContextStart), ct);
                        }
                    }, NdJson);
                }

                var logger = loggers.CreateLogger("Llm.Api.Generate");
                return Results.Stream(async stream =>
                {
                    await WriteLineAsync(stream, new GenerateStartedDto(2, steps, m.Config.ContextLength), ct);
                    using var enumerator = generated.GetEnumerator();
                    var count = 0;
                    for (;;)
                    {
                        // Cancellation is checked before the next token is computed.
                        ct.ThrowIfCancellationRequested();
                        GenerationStep step;
                        try
                        {
                            if (!enumerator.MoveNext())
                            {
                                break;
                            }

                            step = enumerator.Current;
                        }
                        catch (Exception e) when (e is not OperationCanceledException)
                        {
                            logger.LogError(e, "Generation failed after {Count} steps.", count);
                            await WriteLineAsync(stream, new GenerateErrorDto("generation_failed", "Generation failed. Try again."), ct);
                            return;
                        }

                        await WriteLineAsync(stream, new GenerateStepEventDto(count++, step.Token, step.Text, step.Probabilities, step.ContextStart), ct);
                    }

                    await WriteLineAsync(stream, new GenerateCompletedDto(count, "steps"), ct);
                }, NdJson);
            })
            .WithName("Generate")
            .WithSummary("Generates tokens after the prompt and streams one JSON object per step (NDJSON). Set streamVersion 2 for started, step and completed or error records. The same seed gives the same stream.")
            .Produces(StatusCodes.Status200OK, contentType: NdJson)
            .ProducesValidationProblem();
    }

    private static readonly byte[] Newline = Encoding.UTF8.GetBytes("\n");

    private static async Task WriteLineAsync<T>(Stream stream, T record, CancellationToken ct)
    {
        await JsonSerializer.SerializeAsync(stream, record, JsonSerializerOptions.Web, ct);
        await stream.WriteAsync(Newline, ct);
        await stream.FlushAsync(ct);
    }
}
