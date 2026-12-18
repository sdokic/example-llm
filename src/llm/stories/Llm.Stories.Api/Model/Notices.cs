namespace Llm.Stories.Api.Model;

/// <summary>The honest statements every client shows about the stories model.</summary>
public static class Notices
{
   public const string License =
      "The training data is TinyStories (Eldan and Li), license cdla-sharing-1.0 (Community Data License Agreement, Sharing, version 1.0).";

   public static IReadOnlyList<string> For(int parameterCount) =>
   [
      "This model only continues stories. It is not a chatbot: it does not answer questions or follow instructions.",
      $"It is small ({parameterCount:N0} parameters) and was trained on a small slice of TinyStories, so its stories repeat themselves, contradict themselves and drift off topic.",
      License,
   ];
}
