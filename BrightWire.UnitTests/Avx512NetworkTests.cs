using System.Linq;
using System.Threading.Tasks;
using BrightData;
using BrightData.Avx512;
using BrightData.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// A network trained on the AVX-512 linear algebra provider learns what it learns on the default provider
    /// </summary>
    public class Avx512NetworkTests : UnitTestBase
    {
        [Avx512Fact]
        public async Task SimpleLinear()
        {
            var lap = _context.UseAvx512();

            // y = 2x
            var builder = _context.CreateTableBuilder();
            builder.CreateColumn(BrightDataType.Float, "x");
            builder.CreateColumn(BrightDataType.Float, "y").MetaData.SetTarget(true);
            builder.AddRow(0.1f, 0.2f);
            builder.AddRow(0.2f, 0.4f);
            builder.AddRow(0.3f, 0.6f);
            builder.AddRow(0.4f, 0.8f);
            builder.AddRow(0.5f, 1f);
            using var table = await builder.BuildInMemory();

            var graph = _context.CreateGraphFactory();
            graph.LinearAlgebraProvider.Should().BeSameAs(lap);
            // the settings of NeuralNetworkTests.SimpleLinear, which trains on the default provider
            var model = await graph.TrainSimpleNeuralNetwork(table, table,
                errorMetric: graph.ErrorMetric.CrossEntropy,
                learningRate: 0.3f,
                batchSize: 1,
                hiddenLayerSize: 2,
                numIterations: 120,
                activation: x => x.SigmoidActivation(),
                gradientDescent: x => x.Adam,
                weightInitialisation: x => x.Gaussian
            );

            model.Should().NotBeNull();
            var engine = graph.CreateExecutionEngine(model);
            var result = (await engine.Execute([0.25f]).First()).Output[0][0];
            result.Should().BeInRange(0.45f, 0.55f);
        }
    }
}
