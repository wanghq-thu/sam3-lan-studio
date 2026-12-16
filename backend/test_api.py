from io import BytesIO
from PIL import Image
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from fastapi.testclient import TestClient
from backend.app import main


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
