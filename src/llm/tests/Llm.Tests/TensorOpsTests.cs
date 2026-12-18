using Llm.Core.Tensors;

namespace Llm.Tests;

public class TensorOpsTests
{
    private const float Tol = 1e-5f;

    private static Tensor T(int rows, int cols, params float[] data) => new([rows, cols], data);

    [Fact]
    public void ShapeAndDataLengthMustMatch() =>
        Assert.Throws<ArgumentException>(() => new Tensor([2, 2], [1f, 2f, 3f]));

    [Fact]
    public void MatMulMatchesHandComputation()
    {
        var r = TensorOps.MatMul(T(2, 3, 1, 2, 3, 4, 5, 6), T(3, 2, 7, 8, 9, 10, 11, 12));
        Assert.Equal([2, 2], r.Shape);
        Assert.Equal([58f, 64f, 139f, 154f], r.Data);
    }

    [Fact]
    public void MatMulRejectsMismatchedShapes() =>
        Assert.Throws<ArgumentException>(() => TensorOps.MatMul(T(2, 3, 1, 2, 3, 4, 5, 6), T(2, 2, 1, 2, 3, 4)));

    [Fact]
    public void TransposeSwapsAxes()
    {
        var r = TensorOps.Transpose(T(2, 3, 1, 2, 3, 4, 5, 6));
        Assert.Equal([3, 2], r.Shape);
        Assert.Equal([1f, 4f, 2f, 5f, 3f, 6f], r.Data);
    }

    [Fact]
    public void AddBiasAddsToEveryRow()
    {
        var r = TensorOps.AddBias(T(2, 2, 1, 2, 3, 4), new Tensor([2], [10f, 20f]));
        Assert.Equal([11f, 22f, 13f, 24f], r.Data);
    }

    [Fact]
    public void OperationsDoNotModifyTheirInputs()
    {
        var a = T(2, 2, 1, 2, 3, 4);
        TensorOps.CausalMask(a);
        TensorOps.Scale(a, 2f);
        Assert.Equal([1f, 2f, 3f, 4f], a.Data);
    }

    [Fact]
    public void SoftmaxRowsSumToOneAndKeepOrder()
    {
        var r = TensorOps.Softmax(T(2, 3, 1, 2, 3, 0, 0, 0));
        for (var i = 0; i < 2; i++)
        {
            Assert.Equal(1f, r.Row(i).ToArray().Sum(), Tol);
        }

        Assert.True(r[0, 0] < r[0, 1] && r[0, 1] < r[0, 2]);
        Assert.Equal(1f / 3f, r[1, 0], Tol);
    }

    [Fact]
    public void SoftmaxIsStableForLargeValues()
    {
        var r = TensorOps.Softmax(T(1, 3, 1000, 1000, 1000));
        Assert.All(r.Data, v => Assert.Equal(1f / 3f, v, Tol));
    }

    [Fact]
    public void LayerNormGivesZeroMeanAndUnitVariance()
    {
        var gain = new Tensor([4], [1f, 1f, 1f, 1f]);
        var bias = new Tensor([4], [0f, 0f, 0f, 0f]);
        var r = TensorOps.LayerNorm(T(1, 4, 1, 2, 3, 4), gain, bias);
        var row = r.Row(0).ToArray();
        Assert.Equal(0f, row.Average(), Tol);
        Assert.Equal(1f, row.Select(v => v * v).Average(), 1e-3f); // epsilon keeps it just below 1
    }

    [Fact]
    public void LayerNormAppliesGainAndBias()
    {
        var r = TensorOps.LayerNorm(T(1, 2, -1, 1), new Tensor([2], [2f, 2f]), new Tensor([2], [5f, 5f]), epsilon: 0f);
        Assert.Equal([3f, 7f], r.Data);
    }

    [Fact]
    public void GeluMatchesKnownPoints()
    {
        var r = TensorOps.Gelu(T(1, 4, 0, 1, -1, 10));
        Assert.Equal(0f, r.Data[0], Tol);
        Assert.Equal(0.841192f, r.Data[1], 1e-4f);
        Assert.Equal(-0.158808f, r.Data[2], 1e-4f);
        Assert.Equal(10f, r.Data[3], 1e-3f);
    }

    [Fact]
    public void CausalMaskHidesFuturePositionsAfterSoftmax()
    {
        var masked = TensorOps.CausalMask(T(3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1));
        Assert.Equal(TensorOps.MaskedScore, masked[0, 1]);
        Assert.Equal(1f, masked[1, 1]);
        var w = TensorOps.Softmax(masked);
        Assert.Equal(1f, w[0, 0], Tol);
        Assert.Equal(0f, w[0, 1]);
        Assert.Equal(0.5f, w[1, 0], Tol);
        Assert.Equal(0f, w[1, 2]);
        Assert.Equal(1f / 3f, w[2, 2], Tol);
    }

    [Fact]
    public void SliceAndConcatColumnsRoundTrip()
    {
        var a = T(2, 4, 1, 2, 3, 4, 5, 6, 7, 8);
        var left = TensorOps.SliceColumns(a, 0, 2);
        var right = TensorOps.SliceColumns(a, 2, 2);
        Assert.Equal([3f, 4f, 7f, 8f], right.Data);
        Assert.Equal(a.Data, TensorOps.ConcatColumns([left, right]).Data);
    }

    [Fact]
    public void GatherRowsCopiesRequestedRows()
    {
        var r = TensorOps.GatherRows(T(3, 2, 1, 2, 3, 4, 5, 6), [2, 0, 2]);
        Assert.Equal([5f, 6f, 1f, 2f, 5f, 6f], r.Data);
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorOps.GatherRows(T(3, 2, 1, 2, 3, 4, 5, 6), [3]));
    }
}
