-- STM across threads: a contended counter, a transaction that blocks in
-- retry until another thread's commit wakes it, and a bounded queue between
-- a producer and a consumer.
import Control.Concurrent
import Control.Concurrent.STM
import Control.Monad

main :: IO ()
main = do
  counter <- newTVarIO (0 :: Int)
  done <- newEmptyMVar
  forM_ [1 .. 4 :: Int] $ \_ -> forkIO $ do
    replicateM_ 500 $ atomically $ readTVar counter >>= writeTVar counter . (+ 1)
    putMVar done ()
  replicateM_ 4 (takeMVar done)
  readTVarIO counter >>= print

  gate <- newTVarIO False
  woke <- newEmptyMVar
  _ <- forkIO $ do
    atomically $ readTVar gate >>= check
    putMVar woke "woken by commit"
  threadDelay 2000
  atomically $ writeTVar gate True
  takeMVar woke >>= putStrLn

  q <- newTBQueueIO 3
  total <- newEmptyMVar
  _ <- forkIO $ do
    xs <- replicateM 100 (atomically (readTBQueue q))
    putMVar total (sum xs)
  forM_ [1 .. 100 :: Int] $ \i -> atomically (writeTBQueue q i)
  takeMVar total >>= print

  ch <- newTChanIO
  forM_ "abc" $ \x -> forkIO (atomically (writeTChan ch x))
  got <- replicateM 3 (atomically (readTChan ch))
  print (length got)

  delay <- registerDelay 1000
  atomically $ readTVar delay >>= check
  putStrLn "delay passed"
