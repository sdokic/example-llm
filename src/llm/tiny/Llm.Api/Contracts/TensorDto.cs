using Llm.Core.Tensors;

namespace Llm.Api.Contracts;

/// <summary>A named, shaped tensor as sent to the client. Values are row-major.</summary>
public sealed record TensorDto(string Name, int[] Shape, float[] Values)
{
    public static TensorDto From(string name, Tensor tensor) => new(name, tensor.Shape, tensor.Data);
}
