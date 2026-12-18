namespace Llm.Core.Model;

/// <summary>One named, shaped parameter tensor.</summary>
public sealed record ParameterInfo(string Name, int[] Shape)
{
   public int Count => Shape.Aggregate(1, (a, b) => a * b);
}
