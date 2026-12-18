using Llm.Api.Contracts;
using Llm.Api.Model;

namespace Llm.Api.Endpoints;

public static class ModelEndpoints
{
    public static void MapModelEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapGet("/api/model", (ModelService m) =>
            {
                var cfg = m.Config;
                var parameters = m.Weights.Spec.Parameters.Select(p => new ParameterCountDto(p.Name, p.Shape, p.Count)).ToList();
                var vocabulary = Enumerable.Range(0, m.Tokenizer.VocabSize).Select(m.Tokenizer.TokenText).ToArray();
                return new ModelResponse(
                    new ModelConfigDto(cfg.VocabSize, cfg.DModel, cfg.ContextLength, cfg.Heads, cfg.HeadSize, cfg.FeedForward),
                    vocabulary,
                    parameters,
                    m.Weights.Spec.TotalCount,
                    ModelService.WeightsNote,
                    RequestLimits.Capabilities(cfg.VocabSize, cfg.ContextLength));
            })
            .WithName("GetModel")
            .WithSummary("Model config, vocabulary, the parameter count of every tensor and the request limits and defaults (capabilities).")
            .Produces<ModelResponse>();

        app.MapGet("/api/weights", (ModelService m) =>
                new WeightsResponse(m.Weights.Spec.Parameters.Select(p => TensorDto.From(p.Name, m.Weights.Get(p.Name))).ToList()))
            .WithName("GetWeights")
            .WithSummary("Every weight tensor with its name, shape and row-major values.")
            .Produces<WeightsResponse>();
    }
}
