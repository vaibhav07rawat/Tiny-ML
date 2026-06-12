import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

class TFLiteService:
    @staticmethod
    def evaluate_tflite_model(tflite_model: bytes, X_test_proc: np.ndarray, y_test: np.ndarray) -> tuple[float, np.ndarray]:
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        preds = []
        # Support both floating point and quantized int8 operations
        is_int8 = input_details[0]["dtype"] == np.int8
        
        # Check scale and zero_point if quantized
        input_scale, input_zero_point = 0.0, 0
        if is_int8:
            input_scale, input_zero_point = input_details[0]["quantization"]
            
        for row in X_test_proc:
            test_sample = row.reshape(1, -1).astype(np.float32)
            if is_int8:
                # Quantize input sample
                test_sample = (test_sample / input_scale) + input_zero_point
                test_sample = np.clip(test_sample, -128, 127).astype(np.int8)
                
            interpreter.set_tensor(input_details[0]["index"], test_sample)
            interpreter.invoke()
            
            output_tensor = interpreter.get_tensor(output_details[0]["index"])
            preds.append(int(np.argmax(output_tensor)))
            
        preds = np.array(preds)
        accuracy = float(accuracy_score(y_test, preds))
        return accuracy, preds

    @staticmethod
    def convert_model(tf_model: tf.keras.Model, mode: str, X_calibration: np.ndarray = None) -> bytes:
        converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
        
        if mode == "dynamic_range":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        elif mode == "float16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif mode == "int8":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            if X_calibration is not None:
                def representative_dataset():
                    for i in range(min(100, len(X_calibration))):
                        yield [X_calibration[i:i+1].astype(np.float32)]
                converter.representative_dataset = representative_dataset
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
                
        return converter.convert()
