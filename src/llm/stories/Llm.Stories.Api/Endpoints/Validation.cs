using Llm.Stories.Api.Model;

namespace Llm.Stories.Api.Endpoints;

internal static class Validation
{
   public static IResult Problems(Dictionary<string, string[]> errors) =>
      Results.ValidationProblem(errors, title: "Invalid request");

   /// <summary>503 for every model endpoint while the tokenizer or weights cannot be used. Carries the same
   /// problem codes as <c>/api/stories/status</c>.</summary>
   public static IResult Unavailable(StoriesModelService model) =>
      Results.Problem(
         title: "Model not available",
         detail: model.Problems.Count > 0 ? model.Problems[0].Message : "The stories model is not loaded.",
         statusCode: StatusCodes.Status503ServiceUnavailable,
         extensions: new Dictionary<string, object?>
         {
            ["code"] = model.Problems.Count > 0 ? model.Problems[0].Code : "model-unavailable",
            ["problems"] = model.Problems,
            ["howToFix"] = model.HowToFix,
         });

   public static IResult Busy() =>
      Results.Problem(
         title: "Busy",
         detail: $"{RequestLimits.MaxConcurrentGenerations} generations are already running. Try again in a moment.",
         statusCode: StatusCodes.Status503ServiceUnavailable,
         extensions: new Dictionary<string, object?> { ["code"] = "busy" });
}
