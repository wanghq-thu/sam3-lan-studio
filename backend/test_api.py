from io import BytesIO
from PIL import Image
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from fastapi.testclient import TestClient
from backend.app import main


class Precision(TestCase):
    @patch('torch.cuda.is_available', return_value=True)
    @patch('torch.cuda.is_bf16_supported')
    def test_selection(self, supported, available):
        import torch
        for mode, native, expected in [('auto', True, torch.bfloat16), ('auto', False, torch.float32),
                                       ('bf16', True, torch.bfloat16), ('fp32', True, torch.float32)]:
            with self.subTest(mode=mode, native=native), patch.dict('os.environ', SAM3_DTYPE=mode):
                supported.return_value = native
                self.assertEqual(main.sam3.inference_dtype(), expected)
                if mode == 'auto':
                    supported.assert_called_with(including_emulation=False)
        supported.return_value = False
        with patch.dict('os.environ', SAM3_DTYPE='bf16'), self.assertRaisesRegex(RuntimeError, 'BF16'):
            main.sam3.inference_dtype()
        with patch.dict('os.environ', SAM3_DTYPE='fp16'), self.assertRaisesRegex(ValueError, 'SAM3_DTYPE'):
            main.sam3.inference_dtype()
        available.return_value = False
        with patch.dict('os.environ', SAM3_DTYPE='auto'), self.assertRaisesRegex(RuntimeError, 'CUDA'):
            main.sam3.inference_dtype()


class API(TestCase):
    def test_warmup_before_ready(self):
        with patch.object(main.sam3, 'load') as load, patch.object(main.sam3, 'segment', return_value={'ms': 1}) as run:
            with TestClient(main.app) as client:
                self.assertTrue(client.get('/api/health').json()['ready'])
                self.assertEqual(run.call_count, 3)
                self.assertTrue(all(call.args[0] is load.return_value for call in run.call_args_list))
                text, point, box = [call.args[2] for call in run.call_args_list]
                self.assertEqual(text.text, 'circle')
                self.assertTrue(point.points)
                self.assertIsNotNone(box.box)
                self.assertFalse(main.images)

    def test_warmup_failure_stops_startup(self):
        with patch.object(main.sam3, 'load'), patch.object(main.sam3, 'segment', side_effect=RuntimeError('warmup')):
            with self.assertRaisesRegex(RuntimeError, 'warmup'), TestClient(main.app):
                self.fail('startup should fail')

    def test_video(self):
        def render(folder, prompt, job):
            self.assertEqual((folder / 'input.mp4').read_bytes(), b'clip')
            self.assertEqual(prompt, 'circle')
            job.result = b'tracked'
            job.progress = {'done': True, 'ids': [0, 1]}

        with patch.object(main, 'load_and_warm_up', return_value=object()), patch.object(main.video, 'render', render), TestClient(main.app) as c:
            def upload(prompt='circle', data=b'clip'):
                return c.post('/api/video', params={'prompt': prompt}, content=data,
                              headers={'content-type': 'application/octet-stream'})
            self.assertEqual(upload(' ').status_code, 400)
            self.assertEqual(upload(data=b'').status_code, 400)
            with patch.object(main.video, 'MAX_BYTES', 3):
                self.assertEqual(upload().status_code, 413)
            with patch.object(main, 'pending', 4):
                self.assertEqual(upload().status_code, 429)
            r = upload()
            self.assertEqual(r.status_code, 202)
            headers = {'x-video': r.text}
            self.assertEqual(c.get('/api/video', headers=headers).json()['ids'], [0, 1])
            self.assertEqual(c.get('/api/video/result', headers={'x-video':'bad'}).status_code, 410)
            self.assertEqual(c.get('/api/video/result', headers=headers).content, b'tracked')
            c.delete('/api/video', headers=headers)
            self.assertEqual(c.get('/api/video', headers=headers).status_code, 410)
            self.assertEqual(main.pending, 0)

    def test_limits(self):
        headers = {'content-type': 'application/octet-stream'}
        sample = Path('frontend/public/sample.png').read_bytes()
        with patch.object(main, 'load_and_warm_up', return_value=None), TestClient(main.app) as c:
            def upload(data):
                return c.post('/api/image', content=data, headers=headers)
            self.assertEqual(upload(b'bad').status_code, 400)
            self.assertEqual(upload(bytes(main.MAX_BYTES+1)).status_code, 413)
            for fmt in ('JPEG', 'WEBP'):
                buf = BytesIO()
                Image.new('RGB', (32, 32)).save(buf, fmt)
                self.assertEqual(upload(buf.getvalue()).status_code, 200)
            key = upload(sample).json()['token']
            other = upload(sample).json()['token']
            self.assertNotEqual(key, other)
            def run(token, **prompt):
                return c.post('/api/segment', headers={'x-image':token}, json=prompt).status_code
            self.assertEqual(run(key, text='car'), 503)
            self.assertEqual(run(key, points=[[640, 10, 1]]), 400)
            with patch.object(main, 'pending', 4):
                self.assertEqual(run(key, text='car'), 429)
            c.delete('/api/image', headers={'x-image':key})
            self.assertEqual(run(key, text='car'), 410)
            self.assertEqual(run(other, text='car'), 503)
            with patch.object(main, 'TTL', -1):
                self.assertEqual(run(upload(sample).json()['token'], text='car'), 410)
