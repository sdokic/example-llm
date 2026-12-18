namespace Llm.Api.Endpoints;

internal static class Validation
{
    public static IResult Problems(Dictionary<string, string[]> errors) =>
        Results.ValidationProblem(errors, title: "Invalid request");

    public static IResult Problem(string field, string message) =>
        Results.ValidationProblem(new Dictionary<string, string[]> { [field] = [message] }, title: "Invalid request");
}
