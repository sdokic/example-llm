using System.Text.Json;
using Microsoft.AspNetCore.SignalR;

namespace Llm.Api.Training;

/// <summary>
/// How training validation failures reach the client. SignalR carries only a string in a HubException, so the message is a
/// versioned JSON object: <c>{"kind":"validation","version":1,"title":"...","errors":{"field":["message"]}}</c>.
/// The title and messages stay readable if a client shows the raw string. Other failures keep plain messages.
/// </summary>
public static class ValidationEnvelope
{
    public const string Kind = "validation";
    public const int Version = 1;
    public const string Title = "Invalid training request";

    public static HubException ToException(IReadOnlyDictionary<string, string[]> errors) =>
        new(JsonSerializer.Serialize(new { kind = Kind, version = Version, title = Title, errors }, JsonSerializerOptions.Web));
}
