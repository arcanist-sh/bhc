{-# LANGUAGE MagicHash, UnboxedTuples #-}
-- async's rawForkIO (fork# and GHC.Conc's ThreadId constructor), its
-- asyncExceptionTo/FromException instances, and the BlockedIndefinitely
-- exceptions (which bhc never throws, but which can be caught); a thread
-- forked under mask_ is killable inside unsafeUnmask; MaskingState and yield.
module Main where

import Control.Concurrent
import Control.Exception
import GHC.Conc (ThreadId (..))
import GHC.Exts
import GHC.IO (IO (..), unsafeUnmask)

rawForkIO :: IO () -> IO ThreadId
rawForkIO action = IO $ \s ->
  case fork# act s of (# s1, tid #) -> (# s1, ThreadId tid #)
  where
    (IO act) = action

data Stop = Stop deriving Show

instance Exception Stop where
  fromException = asyncExceptionFromException
  toException = asyncExceptionToException

spin :: Int -> IO ()
spin n = if n > 0 then return () >> spin (n - 1) else spin 1000000

main :: IO ()
main = do
  box <- newEmptyMVar
  t <- rawForkIO (putMVar box (6 * 7 :: Int))
  takeMVar box >>= print
  me <- myThreadId
  print (t == t, t == me)
  r <- try (throwIO Stop)
  case r of
    Left Stop -> putStrLn "caught Stop"
    Right () -> putStrLn "no exception"
  print BlockedIndefinitelyOnMVar
  r2 <- try (throwIO BlockedIndefinitelyOnSTM)
  putStrLn (either (\BlockedIndefinitelyOnSTM -> "caught STM block") (const "none") r2)
  done <- newEmptyMVar
  ready <- newEmptyMVar
  victim <- mask_ $ forkIO $
    (putMVar ready () >> unsafeUnmask (spin 1000000))
      `catch` \e -> putMVar done ("killed: " ++ show (e :: SomeException))
  takeMVar ready
  threadDelay 20000
  killThread victim
  takeMVar done >>= putStrLn
  getMaskingState >>= print
  mask_ (getMaskingState >>= print)
  uninterruptibleMask_ (getMaskingState >>= print)
  s <- mask_ getMaskingState
  print (s == MaskedInterruptible, s /= Unmasked)
  fin <- newEmptyMVar
  _ <- forkIO (mapM_ (\i -> yield >> putStrLn ("child " ++ show i)) [1, 2 :: Int] >> putMVar fin ())
  yield
  takeMVar fin
