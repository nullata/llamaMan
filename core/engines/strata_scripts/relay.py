import asyncio, os
async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except OSError:
        pass
    finally:
        w.close()
async def handle(cr, cw):
    try:
        sr, sw = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", int(os.environ["SERVE_PORT"])), 2)
    except (OSError, asyncio.TimeoutError):
        cw.close()
        return
    await asyncio.gather(pipe(cr, sw), pipe(sr, cw))
async def main():
    server = await asyncio.start_server(handle, os.environ["HOST"], int(os.environ["PORT"]))
    async with server:
        await server.serve_forever()
asyncio.run(main())
