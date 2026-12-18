namespace Llm.Api.Contracts;

/// <summary>First record of a version 2 stream, with the values the server resolved.</summary>
public sealed record GenerateStartedDto(int StreamVersion, int TotalSteps, int ContextLength)
{
    public string Type => "started";
}

/// <summary>A version 2 step record: the legacy step payload plus a type tag.</summary>
public sealed record GenerateStepEventDto(int Step, int Token, string Text, float[] Probabilities, int ContextStart)
{
    public string Type => "step";
}

/// <summary>The only record that means success. It is written after every requested step was written.</summary>
public sealed record GenerateCompletedDto(int GeneratedSteps, string FinishReason)
{
    public string Type => "completed";
}

/// <summary>A generation failure after the response started. The message never carries exception details.</summary>
public sealed record GenerateErrorDto(string Code, string Message)
{
    public string Type => "error";
}
