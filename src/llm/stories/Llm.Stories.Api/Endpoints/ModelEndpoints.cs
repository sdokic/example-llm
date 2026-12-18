using Llm.Stories.Api.Contracts;
using Llm.Stories.Api.Model;

namespace Llm.Stories.Api.Endpoints;

public static class ModelEndpoints
{
   public static void MapModelEndpoints(this IEndpointRouteBuilder app)
   {
      app.MapGet("/api/stories/status", (StoriesModelService m) => TypedResults.Ok(m.Status()))
         .WithName("StoriesStatus")
         .WithSummary("Whether the stories model is loaded. When it is not, lists what is missing and the commands that produce it.")
         .Produces<StatusResponse>();

      app.MapGet("/api/stories/model", (StoriesModelService m) =>
         {
            if (m.Loaded is not { } loaded)
               return Validation.Unavailable(m);

            var config = loaded.Weights.Config;
            var tensors = loaded.Spec.Tensors.Select(t => new TensorInfoDto(t.Name, t.Shape, t.Count)).ToList();
            return TypedResults.Ok(new ModelResponse(
               new StoriesConfigDto(config.Blocks, config.DModel, config.Heads, config.HeadSize, config.FeedForward, config.Context, config.Vocab),
               new ParametersDto(loaded.Spec.Total, tensors),
               new TokenizerSummaryDto(loaded.Tokenizer.VocabSize, loaded.Tokenizer.EndId, loaded.Tokenizer.Identity),
               RequestLimits.Capabilities(loaded.Tokenizer.VocabSize),
               Notices.For(loaded.Spec.Total)));
         })
         .WithName("StoriesModel")
         .WithSummary("Config, per-tensor parameter counts and their total (computed from the config), the tokenizer summary, the request limits and defaults, and the notices every client shows.")
         .Produces<ModelResponse>()
         .ProducesProblem(StatusCodes.Status503ServiceUnavailable);
   }
}
