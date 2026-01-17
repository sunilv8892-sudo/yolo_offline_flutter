import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:camera/camera.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: "Sunil's YOLO Detector",
      theme: ThemeData(primarySwatch: Colors.blue, useMaterial3: true),
      home: const YoloHome(),
    );
  }
}

class YoloHome extends StatefulWidget {
  const YoloHome({super.key});

  @override
  State<YoloHome> createState() => _YoloHomeState();
}

class _YoloHomeState extends State<YoloHome> {
  CameraController? _cameraController;
  Interpreter? _interpreter;
  bool _busy = false;
  String _status = 'Initializing...';
  List<String> _labels = [];
  List<Detection> _detections = [];
  double _confidenceThreshold = 0.5;
  int _inferenceTime = 0;
  bool _isDetecting = false;

  @override
  void initState() {
    super.initState();
    _initializeCamera();
    _loadModel();
  }

  Future<void> _initializeCamera() async {
    try {
      final cameras = await availableCameras();

      // Print available cameras for debugging
      for (int i = 0; i < cameras.length; i++) {
        debugPrint('Camera $i: ${cameras[i].name} - ${cameras[i].lensDirection}');
      }

      // Try to find main back camera first, then any back camera
      CameraDescription? selectedCamera;
      try {
        // Look for main camera (usually has higher sensor size or specific name)
        selectedCamera = cameras.firstWhere(
          (camera) => camera.lensDirection == CameraLensDirection.back &&
                     (camera.name.toLowerCase().contains('main') ||
                      camera.name.toLowerCase().contains('back') ||
                      !camera.name.toLowerCase().contains('ultra') &&
                      !camera.name.toLowerCase().contains('wide')),
          orElse: () => cameras.firstWhere(
            (camera) => camera.lensDirection == CameraLensDirection.back,
            orElse: () => cameras.first,
          ),
        );
      } catch (e) {
        // Fallback to any back camera
        selectedCamera = cameras.firstWhere(
          (camera) => camera.lensDirection == CameraLensDirection.back,
          orElse: () => cameras.first,
        );
      }

      debugPrint('Selected camera: ${selectedCamera.name}');

      _cameraController = CameraController(
        selectedCamera,
        ResolutionPreset.medium, // Changed back to medium for better quality
        enableAudio: false,
      );

      await _cameraController!.initialize();
      if (mounted) {
        setState(() {});
        _startDetection();
      }
    } catch (e) {
      debugPrint('❌ Camera init error: $e');
      setState(() => _status = 'Camera error: $e');
    }
  }

  Future<void> _loadModel() async {
    try {
      debugPrint('🔄 Loading YOLO model...');
      _interpreter = await Interpreter.fromAsset(
        'assets/models/yolov8n.tflite',
        options: InterpreterOptions()..threads = 2,
      );
      debugPrint('✅ YOLO model loaded');
      await _loadLabels();
      setState(() => _status = 'Ready');
    } catch (e) {
      debugPrint('❌ Model load error: $e');
      setState(() => _status = 'Model load failed: $e');
    }
  }

  Future<void> _loadLabels() async {
    try {
      debugPrint('🔄 Loading labels...');
      final csv = await rootBundle.loadString('assets/labels/coco.txt');
      _labels = csv
          .split('\n')
          .map((line) => line.trim())
          .where((line) => line.isNotEmpty)
          .toList();
      debugPrint('✅ Loaded ${_labels.length} labels');
    } catch (e) {
      debugPrint('❌ Label load error: $e');
    }
  }

  void _startDetection() {
    if (_cameraController == null || !_cameraController!.value.isInitialized) return;

    _isDetecting = true;
    _detectObjects();
  }

  void _stopDetection() {
    _isDetecting = false;
  }

  Future<void> _detectObjects() async {
    if (!_isDetecting || _busy || _interpreter == null || _cameraController == null) return;

    setState(() => _busy = true);

    try {
      // Capture image from camera
      final image = await _cameraController!.takePicture();

      // Process the image
      final detections = await _runYoloOnFrame(image.path);

      if (mounted) {
        setState(() {
          _detections = detections;
          _busy = false;
          _status = detections.isEmpty
              ? 'No objects (${_inferenceTime}ms)'
              : '${detections.length} detected (${_inferenceTime}ms)';
        });
      }

      // Clean up the temporary file
      await File(image.path).delete();

      // Continue detection if still active
      if (_isDetecting) {
        Future.delayed(const Duration(milliseconds: 750), _detectObjects); // Increased from 500ms to 750ms
      }
    } catch (e) {
      debugPrint('❌ Detection error: $e');
      if (mounted) {
        setState(() {
          _busy = false;
          _status = 'Detection error';
        });
      }
      // Retry after error
      if (_isDetecting) {
        Future.delayed(const Duration(seconds: 1), _detectObjects);
      }
    }
  }

  Future<List<Detection>> _runYoloOnFrame(String imagePath) async {
    try {
      if (_interpreter == null) return [];

      final bytes = await File(imagePath).readAsBytes();
      final img.Image? image = img.decodeImage(bytes);
      if (image == null) return [];

      // Resize to model input size
      final resized = img.copyResize(image, width: 320, height: 320);

      // Normalize pixels
      final input = Float32List(1 * 320 * 320 * 3);
      int index = 0;
      for (int y = 0; y < 320; y++) {
        for (int x = 0; x < 320; x++) {
          final p = resized.getPixel(x, y);
          input[index++] = p.r / 255.0;
          input[index++] = p.g / 255.0;
          input[index++] = p.b / 255.0;
        }
      }

      // Run inference
      final stopwatch = Stopwatch()..start();
      final inputTensor = input.reshape([1, 320, 320, 3]);
      final output = List.generate(
        1,
        (_) => List.generate(84, (_) => List.filled(2100, 0.0)),
      );

      _interpreter!.run(inputTensor, output);
      stopwatch.stop();
      _inferenceTime = stopwatch.elapsedMilliseconds;

      // Decode detections
      return _decode(output);
    } catch (e) {
      debugPrint('❌ Frame processing error: $e');
      return [];
    }
  }

  List<Detection> _decode(List output) {
    try {
      final threshold = _confidenceThreshold;
      const int numClasses = 80;
      const double nmsThreshold = 0.4; // IoU threshold for NMS
      final List<Detection> detections = [];

      // Collect all detections above threshold
      for (int i = 0; i < 2100; i++) {
        double bestScore = 0;
        int bestClass = -1;

        // Find best class score (original working approach)
        for (int c = 0; c < numClasses; c++) {
          final double score = (output[0][4 + c][i] as num).toDouble();
          if (score > bestScore) {
            bestScore = score;
            bestClass = c;
          }
        }

        // Only process if this detection passes threshold
        if (bestScore > threshold && bestClass >= 0 && bestClass < numClasses) {
          try {
            // Get bbox coordinates
            final double x = (output[0][0][i] as num).toDouble();
            final double y = (output[0][1][i] as num).toDouble();
            final double w = (output[0][2][i] as num).toDouble();
            final double h = (output[0][3][i] as num).toDouble();

            final label = bestClass < _labels.length
                ? _labels[bestClass]
                : 'Class $bestClass';

            detections.add(Detection(
              label: label,
              score: bestScore,
              classId: bestClass,
              x: x,
              y: y,
              width: w,
              height: h,
            ));
          } catch (e) {
            debugPrint('Error creating detection: $e');
          }
        }
      }

      // Sort by confidence (highest first)
      detections.sort((a, b) => b.score.compareTo(a.score));

      // Apply Non-Maximum Suppression (NMS) to remove duplicate detections
      final List<Detection> nmsDetections = [];
      for (final detection in detections) {
        bool keep = true;
        for (final nmsDetection in nmsDetections) {
          // Calculate IoU (Intersection over Union)
          final iou = _calculateIoU(detection, nmsDetection);
          if (iou > nmsThreshold) {
            keep = false;
            break;
          }
        }
        if (keep) {
          nmsDetections.add(detection);
        }
      }

      debugPrint('Detections (before NMS): ${detections.length}, (after NMS): ${nmsDetections.length}');
      for (var det in nmsDetections) {
        debugPrint('  ✓ ${det.label} - ${(det.score * 100).toStringAsFixed(1)}%');
      }

      return nmsDetections;
    } catch (e) {
      debugPrint('❌ Decode error: $e');
      return [];
    }
  }

  double _calculateIoU(Detection box1, Detection box2) {
    // Convert center coordinates to corner coordinates
    final x1_min = box1.x - box1.width / 2;
    final y1_min = box1.y - box1.height / 2;
    final x1_max = box1.x + box1.width / 2;
    final y1_max = box1.y + box1.height / 2;

    final x2_min = box2.x - box2.width / 2;
    final y2_min = box2.y - box2.height / 2;
    final x2_max = box2.x + box2.width / 2;
    final y2_max = box2.y + box2.height / 2;

    // Calculate intersection area
    final xA = (x1_min > x2_min) ? x1_min : x2_min;
    final yA = (y1_min > y2_min) ? y1_min : y2_min;
    final xB = (x1_max < x2_max) ? x1_max : x2_max;
    final yB = (y1_max < y2_max) ? y1_max : y2_max;

    final interArea = ((xB - xA) > 0 && (yB - yA) > 0)
        ? (xB - xA) * (yB - yA)
        : 0.0;

    // Calculate union area
    final box1Area = box1.width * box1.height;
    final box2Area = box2.width * box2.height;
    final unionArea = box1Area + box2Area - interArea;

    // Calculate IoU
    return unionArea > 0 ? interArea / unionArea : 0.0;
  }

  @override
  void dispose() {
    _stopDetection();
    _cameraController?.dispose();
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        backgroundColor: Colors.black.withValues(alpha: 0.8),
        elevation: 0,
        title: Row(
          children: [
            Icon(Icons.visibility, color: Colors.blue[400]),
            const SizedBox(width: 8),
            const Text(
              'YOLO Live Vision',
              style: TextStyle(
                color: Colors.white,
                fontWeight: FontWeight.bold,
                fontSize: 18,
              ),
            ),
          ],
        ),
        actions: [
          Container(
            margin: const EdgeInsets.symmetric(vertical: 8, horizontal: 12),
            child: ElevatedButton.icon(
              onPressed: () {
                if (_isDetecting) {
                  _stopDetection();
                } else {
                  _startDetection();
                }
                setState(() {});
              },
              icon: Icon(
                _isDetecting ? Icons.stop : Icons.play_arrow,
                size: 18,
              ),
              label: Text(_isDetecting ? 'STOP' : 'START'),
              style: ElevatedButton.styleFrom(
                backgroundColor: _isDetecting ? Colors.red[600] : Colors.green[600],
                foregroundColor: Colors.white,
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(20),
                ),
              ),
            ),
          ),
        ],
      ),
      body: _cameraController == null || !_cameraController!.value.isInitialized
          ? Container(
              color: Colors.black,
              child: const Center(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    CircularProgressIndicator(color: Colors.blue),
                    SizedBox(height: 20),
                    Text(
                      'Initializing Camera...',
                      style: TextStyle(color: Colors.white, fontSize: 16),
                    ),
                  ],
                ),
              ),
            )
          : Stack(
              children: [
                // Camera preview - simple fit box approach
                Container(
                  color: Colors.black,
                  child: FittedBox(
                    fit: BoxFit.contain,
                    child: SizedBox(
                      width: _cameraController!.value.previewSize?.height ?? 1080,
                      height: _cameraController!.value.previewSize?.width ?? 1920,
                      child: CameraPreview(_cameraController!),
                    ),
                  ),
                ),

                // Detection overlay - match camera preview
                if (_detections.isNotEmpty)
                  Positioned.fill(
                    child: FittedBox(
                      fit: BoxFit.contain,
                      child: SizedBox(
                        width: _cameraController!.value.previewSize?.height ?? 1080,
                        height: _cameraController!.value.previewSize?.width ?? 1920,
                        child: CustomPaint(
                          painter: DetectionPainter(_detections),
                        ),
                      ),
                    ),
                  ),

                // Top status bar
                Positioned(
                  top: 0,
                  left: 0,
                  right: 0,
                  child: Container(
                    padding: const EdgeInsets.all(16),
                    decoration: BoxDecoration(
                      gradient: LinearGradient(
                        begin: Alignment.topCenter,
                        end: Alignment.bottomCenter,
                        colors: [
                          Colors.black.withValues(alpha: 0.8),
                          Colors.black.withValues(alpha: 0.4),
                          Colors.transparent,
                        ],
                      ),
                    ),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        // Status info
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                _status,
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 16,
                                  fontWeight: FontWeight.w600,
                                ),
                                overflow: TextOverflow.ellipsis,
                              ),
                              if (_inferenceTime > 0)
                                Text(
                                  '${_inferenceTime}ms • ${(_confidenceThreshold * 100).toStringAsFixed(0)}% confidence',
                                  style: TextStyle(
                                    color: Colors.white.withValues(alpha: 0.8),
                                    fontSize: 12,
                                  ),
                                ),
                            ],
                          ),
                        ),
                        // Detection count badge
                        if (_detections.isNotEmpty)
                          Container(
                            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                            decoration: BoxDecoration(
                              color: Colors.blue[600],
                              borderRadius: BorderRadius.circular(20),
                              boxShadow: [
                                BoxShadow(
                                  color: Colors.black.withValues(alpha: 0.3),
                                  blurRadius: 8,
                                  offset: const Offset(0, 2),
                                ),
                              ],
                            ),
                            child: Text(
                              '${_detections.length} detected',
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 12,
                                fontWeight: FontWeight.bold,
                              ),
                            ),
                          ),
                      ],
                    ),
                  ),
                ),

                // Bottom control panel
                Positioned(
                  bottom: 0,
                  left: 0,
                  right: 0,
                  child: Container(
                    padding: const EdgeInsets.all(20),
                    decoration: BoxDecoration(
                      gradient: LinearGradient(
                        begin: Alignment.bottomCenter,
                        end: Alignment.topCenter,
                        colors: [
                          Colors.black.withValues(alpha: 0.9),
                          Colors.black.withValues(alpha: 0.6),
                          Colors.transparent,
                        ],
                      ),
                    ),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        // Confidence slider
                        Container(
                          padding: const EdgeInsets.all(16),
                          decoration: BoxDecoration(
                            color: Colors.white.withValues(alpha: 0.1),
                            borderRadius: BorderRadius.circular(16),
                            border: Border.all(
                              color: Colors.white.withValues(alpha: 0.2),
                              width: 1,
                            ),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                                children: [
                                  Row(
                                    children: [
                                      Icon(
                                        Icons.tune,
                                        color: Colors.blue[400],
                                        size: 20,
                                      ),
                                      const SizedBox(width: 8),
                                      const Text(
                                        'Confidence Threshold',
                                        style: TextStyle(
                                          color: Colors.white,
                                          fontSize: 14,
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                    ],
                                  ),
                                  Container(
                                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                                    decoration: BoxDecoration(
                                      color: Colors.blue[600],
                                      borderRadius: BorderRadius.circular(12),
                                    ),
                                    child: Text(
                                      '${(_confidenceThreshold * 100).toStringAsFixed(0)}%',
                                      style: const TextStyle(
                                        color: Colors.white,
                                        fontSize: 12,
                                        fontWeight: FontWeight.bold,
                                      ),
                                    ),
                                  ),
                                ],
                              ),
                              const SizedBox(height: 12),
                              SliderTheme(
                                data: SliderThemeData(
                                  activeTrackColor: Colors.blue[400],
                                  inactiveTrackColor: Colors.white.withValues(alpha: 0.3),
                                  thumbColor: Colors.blue[400],
                                  overlayColor: Colors.blue.withValues(alpha: 0.3),
                                  trackHeight: 4,
                                  thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 8),
                                ),
                                child: Slider(
                                  value: _confidenceThreshold,
                                  min: 0.1,
                                  max: 0.9,
                                  divisions: 8,
                                  onChanged: (v) => setState(() => _confidenceThreshold = v),
                                ),
                              ),
                            ],
                          ),
                        ),

                        const SizedBox(height: 16),

                        // Detection results
                        if (_detections.isNotEmpty)
                          Container(
                            constraints: const BoxConstraints(maxHeight: 200),
                            decoration: BoxDecoration(
                              color: Colors.white.withValues(alpha: 0.1),
                              borderRadius: BorderRadius.circular(16),
                              border: Border.all(
                                color: Colors.white.withValues(alpha: 0.2),
                                width: 1,
                              ),
                            ),
                            child: Column(
                              children: [
                                // Header
                                Padding(
                                  padding: const EdgeInsets.all(16),
                                  child: Row(
                                    children: [
                                      Icon(
                                        Icons.search,
                                        color: Colors.green[400],
                                        size: 20,
                                      ),
                                      const SizedBox(width: 8),
                                      const Text(
                                        'Detected Objects',
                                        style: TextStyle(
                                          color: Colors.white,
                                          fontSize: 16,
                                          fontWeight: FontWeight.bold,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                                // Results list
                                ListView.builder(
                                  shrinkWrap: true,
                                  physics: const NeverScrollableScrollPhysics(),
                                  itemCount: _detections.length,
                                  itemBuilder: (context, idx) {
                                    final det = _detections[idx];
                                    return Container(
                                      margin: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
                                      padding: const EdgeInsets.all(12),
                                      decoration: BoxDecoration(
                                        color: Colors.white.withValues(alpha: 0.05),
                                        borderRadius: BorderRadius.circular(12),
                                        border: Border.all(
                                          color: _getConfidenceColor(det.score).withValues(alpha: 0.3),
                                          width: 1,
                                        ),
                                      ),
                                      child: Row(
                                        children: [
                                          // Confidence indicator
                                          Container(
                                            width: 8,
                                            height: 8,
                                            decoration: BoxDecoration(
                                              color: _getConfidenceColor(det.score),
                                              shape: BoxShape.circle,
                                            ),
                                          ),
                                          const SizedBox(width: 12),
                                          // Object info
                                          Expanded(
                                            child: Column(
                                              crossAxisAlignment: CrossAxisAlignment.start,
                                              children: [
                                                Text(
                                                  det.label,
                                                  style: const TextStyle(
                                                    color: Colors.white,
                                                    fontSize: 14,
                                                    fontWeight: FontWeight.w600,
                                                  ),
                                                  overflow: TextOverflow.ellipsis,
                                                ),
                                                Text(
                                                  '${(det.score * 100).toStringAsFixed(1)}% confidence',
                                                  style: TextStyle(
                                                    color: Colors.white.withValues(alpha: 0.7),
                                                    fontSize: 12,
                                                  ),
                                                ),
                                              ],
                                            ),
                                          ),
                                          // Confidence bar
                                          SizedBox(
                                            width: 60,
                                            child: LinearProgressIndicator(
                                              value: det.score,
                                              minHeight: 4,
                                              backgroundColor: Colors.white.withValues(alpha: 0.2),
                                              valueColor: AlwaysStoppedAnimation<Color>(
                                                _getConfidenceColor(det.score),
                                              ),
                                            ),
                                          ),
                                        ],
                                      ),
                                    );
                                  },
                                ),
                                const SizedBox(height: 8),
                              ],
                            ),
                          ),

                        // Empty state
                        if (_detections.isEmpty && _isDetecting)
                          Container(
                            padding: const EdgeInsets.all(24),
                            decoration: BoxDecoration(
                              color: Colors.white.withValues(alpha: 0.1),
                              borderRadius: BorderRadius.circular(16),
                              border: Border.all(
                                color: Colors.white.withValues(alpha: 0.2),
                                width: 1,
                              ),
                            ),
                            child: Column(
                              children: [
                                Icon(
                                  Icons.visibility_off,
                                  color: Colors.white.withValues(alpha: 0.5),
                                  size: 48,
                                ),
                                const SizedBox(height: 12),
                                Text(
                                  'No objects detected',
                                  style: TextStyle(
                                    color: Colors.white.withValues(alpha: 0.7),
                                    fontSize: 16,
                                    fontWeight: FontWeight.w500,
                                  ),
                                ),
                                const SizedBox(height: 4),
                                Text(
                                  'Point camera at objects to detect them',
                                  style: TextStyle(
                                    color: Colors.white.withValues(alpha: 0.5),
                                    fontSize: 12,
                                  ),
                                  textAlign: TextAlign.center,
                                ),
                              ],
                            ),
                          ),
                      ],
                    ),
                  ),
                ),

                // Processing indicator
                if (_busy)
                  Positioned(
                    top: MediaQuery.of(context).size.height / 2 - 30,
                    left: 0,
                    right: 0,
                    child: Center(
                      child: Container(
                        padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
                        decoration: BoxDecoration(
                          color: Colors.black.withValues(alpha: 0.8),
                          borderRadius: BorderRadius.circular(25),
                          border: Border.all(
                            color: Colors.blue[400]!.withValues(alpha: 0.5),
                            width: 1,
                          ),
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            SizedBox(
                              width: 20,
                              height: 20,
                              child: CircularProgressIndicator(
                                strokeWidth: 2,
                                valueColor: AlwaysStoppedAnimation<Color>(Colors.blue[400]!),
                              ),
                            ),
                            const SizedBox(width: 12),
                            const Text(
                              'Analyzing...',
                              style: TextStyle(
                                color: Colors.white,
                                fontSize: 14,
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
              ],
            ),
    );
  }

  Color _getConfidenceColor(double score) {
    if (score >= 0.8) return Colors.green[400]!;
    if (score >= 0.6) return Colors.yellow[400]!;
    if (score >= 0.4) return Colors.orange[400]!;
    return Colors.red[400]!;
  }
}

class Detection {
  Detection({
    required this.label,
    required this.score,
    required this.classId,
    required this.x,
    required this.y,
    required this.width,
    required this.height,
  });
  final String label;
  final double score;
  final int classId;
  final double x;      // Normalized center X (0-1)
  final double y;      // Normalized center Y (0-1)
  final double width;  // Normalized width (0-1)
  final double height; // Normalized height (0-1)
}

class DetectionPainter extends CustomPainter {
  final List<Detection> detections;

  DetectionPainter(this.detections);

  @override
  void paint(Canvas canvas, Size size) {
    if (detections.isEmpty) return;

    for (final detection in detections) {
      final confidence = detection.score;

      // Color based on confidence
      Color boxColor;
      if (confidence >= 0.8) {
        boxColor = Colors.green[400]!;
      } else if (confidence >= 0.6) {
        boxColor = Colors.yellow[400]!;
      } else if (confidence >= 0.4) {
        boxColor = Colors.orange[400]!;
      } else {
        boxColor = Colors.red[400]!;
      }

      // Convert normalized YOLO coordinates to screen coordinates
      final screenX = detection.x * size.width;
      final screenY = detection.y * size.height;
      final screenWidth = detection.width * size.width;
      final screenHeight = detection.height * size.height;

      // Create rectangle from center point
      final rect = Rect.fromCenter(
        center: Offset(screenX, screenY),
        width: screenWidth,
        height: screenHeight,
      );

      // Draw rounded rectangle
      final rrect = RRect.fromRectAndRadius(rect, const Radius.circular(6));
      final paint = Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3.0
        ..color = boxColor;

      canvas.drawRRect(rrect, paint);

      // Draw label background with confidence
      final textPainter = TextPainter(
        textDirection: TextDirection.ltr,
      );

      final label = '${detection.label} ${(detection.score * 100).toStringAsFixed(1)}%';
      textPainter.text = TextSpan(
        text: label,
        style: const TextStyle(
          color: Colors.white,
          fontSize: 12,
          fontWeight: FontWeight.bold,
        ),
      );
      textPainter.layout();

      // Position label above the box (or below if too high)
      double labelY = rect.top - 20;
      if (labelY < 0) {
        labelY = rect.bottom + 2; // Put below if too high
      }

      final labelRect = Rect.fromLTWH(
        rect.left,
        labelY - 2,
        textPainter.width + 8,
        textPainter.height + 4,
      );

      // Draw label background
      final labelBgPaint = Paint()..color = boxColor.withValues(alpha: 0.9);
      canvas.drawRRect(
        RRect.fromRectAndRadius(labelRect, const Radius.circular(4)),
        labelBgPaint,
      );

      // Draw label text
      textPainter.paint(canvas, Offset(rect.left + 4, labelY));

      // Draw confidence indicator dots at corners
      final dotPaint = Paint()..color = boxColor;
      final dotRadius = 4.0;

      // Top-left corner
      canvas.drawCircle(Offset(rect.left, rect.top), dotRadius, dotPaint);
      // Top-right corner
      canvas.drawCircle(Offset(rect.right, rect.top), dotRadius, dotPaint);
      // Bottom-left corner
      canvas.drawCircle(Offset(rect.left, rect.bottom), dotRadius, dotPaint);
      // Bottom-right corner
      canvas.drawCircle(Offset(rect.right, rect.bottom), dotRadius, dotPaint);
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
