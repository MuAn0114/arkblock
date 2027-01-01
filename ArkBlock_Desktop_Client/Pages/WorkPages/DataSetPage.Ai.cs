using ArkBlock.Controls;
using ArkBlock.Datas;
using ArkBlock.Utils;
using CommunityToolkit.WinUI;
using LiveChartsCore;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using Microsoft.UI;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Net.Http;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Windows.Foundation;
using Windows.UI;


namespace ArkBlock.Pages
{
    public sealed partial class DatasetPage : Page
    {
        #region Ai 학습
        private async void CodeConversionButton_Click(object sender, RoutedEventArgs e)
        {
            string json = SaveCanvasToProject();
            if (string.IsNullOrWhiteSpace(json))
            {
                var errorDialog = new ContentDialog
                {
                    Title = "오류",
                    Content = "모델 데이터가 비어 있습니다. 캔버스를 확인해주세요.",
                    CloseButtonText = "확인",
                    XamlRoot = this.Content.XamlRoot
                };
                await errorDialog.ShowAsync();
                return;
            }
            var codeDialog = new ContentDialog
            {
                Title = "코드 변환 기능은 현재 지원되지 않습니다.",
                Content = "이 기능은 향후 업데이트에서 제공될 예정입니다.",
                CloseButtonText = "확인",
                XamlRoot = this.Content.XamlRoot
            };
            await codeDialog.ShowAsync();
        }
        private async void TrainButton_Click(object sender, RoutedEventArgs e)
        {
            try
            {
                string json = SaveCanvasToProject();

                if (string.IsNullOrWhiteSpace(json))
                {
                    var errorDialog = new ContentDialog
                    {
                        Title = "오류",
                        Content = "모델 데이터가 비어 있습니다. 캔버스를 확인해주세요.",
                        CloseButtonText = "확인",
                        XamlRoot = this.Content.XamlRoot
                    };
                    await errorDialog.ShowAsync();
                    return;
                }

                // 확인 다이얼로그
                var jsonDialog = new ContentDialog
                {
                    Title = "모델 구성 확인",
                    Content = new ScrollViewer
                    {
                        Content = new StackPanel
                        {
                            Spacing = 10,
                            Children =
                    {
                        new TextBlock
                        {
                            Text = "프로젝트 설정:",
                            FontWeight = Microsoft.UI.Text.FontWeights.Bold,
                            FontSize = 14
                        },
                        new TextBlock
                        {
                            Text = json,
                            TextWrapping = TextWrapping.Wrap,
                            FontFamily = new FontFamily("Consolas"),
                            FontSize = 12,
                            Foreground = new SolidColorBrush(Colors.Gray)
                        }
                    }
                        },
                        VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                        Height = 500,
                        Width = 700
                    },
                    PrimaryButtonText = "이대로 학습 시작",
                    CloseButtonText = "취소",
                    XamlRoot = this.Content.XamlRoot
                };

                var confirmResult = await jsonDialog.ShowAsync();
                if (confirmResult != ContentDialogResult.Primary)
                    return;

                // 학습 진행 다이얼로그
                var status = new TextBlock
                {
                    Text = "학습을 준비하고 있습니다. 처음에는 데이터셋을 내려받느라 오래 걸릴 수 있습니다.",
                    FontSize = 15,
                    TextWrapping = TextWrapping.Wrap
                };
                var progressBar = new ProgressBar { Maximum = 1 };
                var trainingDialog = new ContentDialog
                {
                    Title = "학습 중...",
                    Content = new StackPanel
                    {
                        Spacing = 12,
                        Width = 450,
                        Children = { progressBar, new ScrollViewer { Content = status, MaxHeight = 350 } }
                    },
                    CloseButtonText = "닫기",
                    XamlRoot = this.Content.XamlRoot,
                    DefaultButton = ContentDialogButton.Close
                };

                // ContentDialog 크기 설정
                trainingDialog.Resources["ContentDialogMaxWidth"] = 1400.0;
                trainingDialog.Resources["ContentDialogMaxHeight"] = 1000.0;

                // 창을 닫으면 연결이 끊기고 서버도 학습을 멈춘다
                using var cancellation = new CancellationTokenSource();
                trainingDialog.Closed += (_, _) => cancellation.Cancel();
                var closed = trainingDialog.ShowAsync();

                try
                {
                    var lossHistory = new List<double>();
                    await foreach (var update in Control.TrainingClient.TrainAsync(json, cancellation.Token))
                    {
                        status.Text = update.Message;
                        progressBar.Value = update.Progress;
                        if (update.Loss is double loss) lossHistory.Add(loss);
                    }

                    ShowTrainingResult(trainingDialog, ModelSerialization.DeserializeModelConfig(json)!, lossHistory.ToArray());
                }
                catch (OperationCanceledException) { }
                catch (Exception ex)
                {
                    trainingDialog.Title = "❌ 학습 실패";
                    status.Text = ex is HttpRequestException
                        ? "학습 서버에 연결할 수 없습니다. server 폴더의 server.py를 먼저 실행해 주세요."
                        : ex.Message;
                }

                await closed;
            }
            catch (Exception ex)
            {
                var errorDialog = new ContentDialog
                {
                    Title = "오류 발생",
                    Content = $"학습 준비 중 오류가 발생했습니다:\n{ex.Message}",
                    CloseButtonText = "확인",
                    XamlRoot = this.Content.XamlRoot
                };
                await errorDialog.ShowAsync();
            }
        }

        private void ShowTrainingResult(ContentDialog trainingDialog, ProjectConfig projectConfig, double[] losses)
        {
            var epochs = Enumerable.Range(1, losses.Length).ToArray();
            var gradientPaint = new LinearGradientPaint(
                new SKColor(231, 76, 60, 40),
                new SKColor(231, 76, 60, 0));

            var chart = new LiveChartsCore.SkiaSharpView.WinUI.CartesianChart
            {
                Series = new ISeries[]
                {
            new LineSeries<double>
            {
                Name = "손실 (Loss)",
                Values = losses,
                Stroke = new SolidColorPaint(SKColor.Parse("#E74C3C"), 4),
                Fill = gradientPaint,
                GeometrySize = 10,
                GeometryStroke = new SolidColorPaint(SKColor.Parse("#E74C3C"), 3),
                GeometryFill = new SolidColorPaint(SKColors.White),
                LineSmoothness = 0.5
            }
                },
                XAxes = new[]
                {
            new LiveChartsCore.SkiaSharpView.Axis
            {
                Name = "Epoch",
                Labels = epochs.Select(e => e.ToString()).ToArray(),
                NamePaint = new SolidColorPaint(SKColor.Parse("#2C3E50")),
                LabelsPaint = new SolidColorPaint(SKColor.Parse("#7F8C8D")),
                SeparatorsPaint = new SolidColorPaint(SKColor.Parse("#ECF0F1"), 1),
                Padding = new LiveChartsCore.Drawing.Padding(10)
            }
        },
                YAxes = new[]
                {
            new LiveChartsCore.SkiaSharpView.Axis
            {
                Name = "손실 값",
                NamePaint = new SolidColorPaint(SKColor.Parse("#2C3E50")),
                LabelsPaint = new SolidColorPaint(SKColor.Parse("#7F8C8D")),
                SeparatorsPaint = new SolidColorPaint(SKColor.Parse("#ECF0F1"), 1),
                MinLimit = 0,
                Padding = new LiveChartsCore.Drawing.Padding(10)
            }
        },
                LegendPosition = LiveChartsCore.Measure.LegendPosition.Top,
                LegendTextPaint = new SolidColorPaint(SKColor.Parse("#2C3E50")),
                Width = 950,
                Height = 550,
                Margin = new Thickness(20)
            };

            var finalLoss = losses[losses.Length - 1];
            var initialLoss = losses[0];
            var improvement = ((initialLoss - finalLoss) / initialLoss * 100);

            trainingDialog.Title = "📊 학습 결과 리포트";

            var scrollViewer = new ScrollViewer
            {
                Width = 1100,
                Height = 850,
                HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                Content = new StackPanel
                {
                    Spacing = 25,
                    HorizontalAlignment = Microsoft.UI.Xaml.HorizontalAlignment.Stretch,
                    Padding = new Thickness(40),
                    Children =
            {
                // 헤더
                new Border
                {
                    Background = new LinearGradientBrush
                    {
                        StartPoint = new Point(0, 0),
                        EndPoint = new Point(1, 0),
                        GradientStops = new GradientStopCollection
                        {
                            new GradientStop { Color = Color.FromArgb(255, 52, 152, 219), Offset = 0 },
                            new GradientStop { Color = Color.FromArgb(255, 46, 204, 113), Offset = 1 }
                        }
                    },
                    CornerRadius = new CornerRadius(12),
                    Padding = new Thickness(25, 20, 25, 20),
                    Child = new TextBlock
                    {
                        Text = "✅ 학습이 성공적으로 완료되었습니다!",
                        FontSize = 24,
                        FontWeight = Microsoft.UI.Text.FontWeights.Bold,
                        Foreground = new SolidColorBrush(Colors.White),
                        HorizontalAlignment = Microsoft.UI.Xaml.HorizontalAlignment.Center
                    }
                },
                
                // 통계 카드
                CreateStatsGrid(projectConfig, epochs, improvement),

                // 손실 정보
                new Border
                {
                    Background = new SolidColorBrush(Color.FromArgb(255, 248, 249, 250)),
                    CornerRadius = new CornerRadius(10),
                    Padding = new Thickness(25, 20, 25, 20),
                    BorderBrush = new SolidColorBrush(Color.FromArgb(255, 222, 226, 230)),
                    BorderThickness = new Thickness(1),
                    Child = new StackPanel
                    {
                        Spacing = 12,
                        Children =
                        {
                            new TextBlock
                            {
                                Text = "손실 값 변화",
                                FontSize = 18,
                                FontWeight = Microsoft.UI.Text.FontWeights.SemiBold,
                                Foreground = new SolidColorBrush(Color.FromArgb(255, 44, 62, 80))
                            },
                            CreateLossComparisonGrid(initialLoss, finalLoss)
                        }
                    }
                },

                // 차트
                new Border
                {
                    Background = new SolidColorBrush(Colors.White),
                    CornerRadius = new CornerRadius(12),
                    BorderBrush = new SolidColorBrush(Color.FromArgb(255, 222, 226, 230)),
                    BorderThickness = new Thickness(1),
                    Child = chart
                }
            }
                }
            };

            trainingDialog.Content = scrollViewer;
        }

        // 통계 그리드 생성 헬퍼 메서드
        private Grid CreateStatsGrid(ProjectConfig projectConfig, int[] epochs, double improvement)
        {
            var grid = new Grid
            {
                ColumnDefinitions =
        {
            new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) },
            new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) },
            new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) },
            new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) }
        },
                ColumnSpacing = 15
            };

            grid.Children.Add(CreateStatCard("🎯", "Framework", projectConfig.freamworktype.ToString(), "#3498DB", 0));
            grid.Children.Add(CreateStatCard("🔄", "Epochs", epochs.Length.ToString(), "#9B59B6", 1));
            grid.Children.Add(CreateStatCard("📦", "Batch Size", projectConfig.modelconfig.fit.batch_size.ToString(), "#E67E22", 2));
            grid.Children.Add(CreateStatCard("📉", "개선율", $"{improvement:F1}%", "#27AE60", 3));

            return grid;
        }

        // 손실 비교 그리드 생성 헬퍼 메서드
        private Grid CreateLossComparisonGrid(double initialLoss, double finalLoss)
        {
            var grid = new Grid
            {
                ColumnDefinitions =
        {
            new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) },
            new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) }
        },
                ColumnSpacing = 20
            };

            grid.Children.Add(CreateLossInfo("초기 손실", initialLoss, "#E74C3C", 0));
            grid.Children.Add(CreateLossInfo("최종 손실", finalLoss, "#27AE60", 1));

            return grid;
        }

        // 통계 카드 생성 헬퍼 메서드
        private Border CreateStatCard(string icon, string label, string value, string colorHex, int column)
        {
            var border = new Border
            {
                Background = new SolidColorBrush(Colors.White),
                CornerRadius = new CornerRadius(10),
                Padding = new Thickness(20, 16, 20, 16),
                BorderBrush = new SolidColorBrush(Color.FromArgb(255, 222, 226, 230)),
                BorderThickness = new Thickness(1),
                Child = new StackPanel
                {
                    Spacing = 6,
                    Children =
            {
                new TextBlock
                {
                    Text = icon,
                    FontSize = 28,
                    HorizontalAlignment = Microsoft.UI.Xaml.HorizontalAlignment.Center
                },
                new TextBlock
                {
                    Text = label,
                    FontSize = 12,
                    Foreground = new SolidColorBrush(Color.FromArgb(255, 127, 140, 141)),
                    HorizontalAlignment = Microsoft.UI.Xaml.HorizontalAlignment.Center
                },
                new TextBlock
                {
                    Text = value,
                    FontSize = 20,
                    FontWeight = Microsoft.UI.Text.FontWeights.Bold,
                    Foreground = new SolidColorBrush(ColorFromHex(colorHex)),
                    HorizontalAlignment = Microsoft.UI.Xaml.HorizontalAlignment.Center
                }
            }
                }
            };
            Grid.SetColumn(border, column);
            return border;
        }

        // 손실 정보 생성 헬퍼 메서드
        private StackPanel CreateLossInfo(string label, double value, string colorHex, int column)
        {
            var panel = new StackPanel
            {
                Spacing = 5,
                Children =
        {
            new TextBlock
            {
                Text = label,
                FontSize = 14,
                Foreground = new SolidColorBrush(Color.FromArgb(255, 127, 140, 141))
            },
            new TextBlock
            {
                Text = value.ToString("F4"),
                FontSize = 24,
                FontWeight = Microsoft.UI.Text.FontWeights.Bold,
                Foreground = new SolidColorBrush(ColorFromHex(colorHex))
            }
        }
            };
            Grid.SetColumn(panel, column);
            return panel;
        }

        // Hex to Color 변환 헬퍼 메서드
        private Color ColorFromHex(string hex)
        {
            hex = hex.Replace("#", "");
            byte r = Convert.ToByte(hex.Substring(0, 2), 16);
            byte g = Convert.ToByte(hex.Substring(2, 2), 16);
            byte b = Convert.ToByte(hex.Substring(4, 2), 16);
            return Color.FromArgb(255, r, g, b);
        }
        #endregion
        #region 디버그 테스트용
        private string GenerateBuilderDebugInfo(ProjectConfig config)
        {
            var sb = new StringBuilder();

            sb.AppendLine("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
            sb.AppendLine("📦 ProjectConfig 구성 정보");
            sb.AppendLine("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

            // Framework 정보
            sb.AppendLine($"🔧 Framework: {config.freamworktype}");
            sb.AppendLine($"📊 Model Version: {config.modelconfig.version}\n");

            // Layers 정보
            sb.AppendLine($"🧱 Layers ({config.modelconfig.layers.Count}개):");
            sb.AppendLine("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
            foreach (var layer in config.modelconfig.layers)
            {
                sb.AppendLine($"\n  📍 Layer ID: {layer.id}");
                sb.AppendLine($"     Type: {layer.type}");
                sb.AppendLine($"     Previous IDs: [{string.Join(", ", layer.prev_ids)}]");
                sb.AppendLine($"     Next IDs: [{string.Join(", ", layer.next_ids)}]");

                if (layer.options != null && layer.options.Count > 0)
                {
                    sb.AppendLine($"     Options:");
                    foreach (var opt in layer.options)
                    {
                        sb.AppendLine($"       • {opt.Key}: {opt.Value}");
                    }
                }
            }

            // Compile 정보
            sb.AppendLine("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
            sb.AppendLine("⚙️ Compile Configuration:");
            sb.AppendLine("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
            sb.AppendLine($"  Optimizer: {config.modelconfig.compile.optimizer.type}");
            sb.AppendLine($"  Learning Rate: {config.modelconfig.compile.optimizer.learning_rate}");
            sb.AppendLine($"  Loss: {config.modelconfig.compile.loss}");
            sb.AppendLine($"  Metrics: [{string.Join(", ", config.modelconfig.compile.metrics)}]");

            // Fit 정보
            sb.AppendLine("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
            sb.AppendLine("🎯 Training Configuration:");
            sb.AppendLine("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
            sb.AppendLine($"  Epochs: {config.modelconfig.fit.epochs}");
            sb.AppendLine($"  Batch Size: {config.modelconfig.fit.batch_size}");

            sb.AppendLine("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");

            return sb.ToString();
        }
        #endregion
    }
}