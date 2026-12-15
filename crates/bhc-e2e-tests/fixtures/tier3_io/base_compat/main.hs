{-# LANGUAGE ImplicitParams, TypeApplications #-}
-- Pieces of base that packages use: throw outside IO, a qualified builtin
-- next to a local definition of the same name, ?callStack, $!! and a
-- wildcard type application.
import Control.DeepSeq (($!!))
import Control.Exception (ErrorCall (..), IOException, evaluate, try)
import qualified Control.Exception as E
import Control.Concurrent.STM
import GHC.Stack (HasCallStack, getCallStack)

-- A module's own `throw` must not capture `E.throw`.
throw :: String -> IO a
throw msg = ioError (userError msg)

impure :: Int -> Int
impure n = if n >= 0 then n else E.throw (ErrorCall "negative")

stackDepth :: HasCallStack => Int
stackDepth = length (getCallStack ?callStack)

main :: IO ()
main = do
  print (impure 3)
  r <- try (evaluate (impure (-1)))
  putStrLn (either (\e -> "caught " ++ show (e :: ErrorCall)) show r)
  tv <- newTVarIO (0 :: Int)
  r2 <- try (atomically (writeTVar tv 5 >> E.throw (userError "in stm")))
  putStrLn (either (\e -> "caught " ++ show (e :: IOException)) (const "none") r2)
  readTVarIO tv >>= print
  r3 <- try (throw "local throw")
  putStrLn (either (\e -> "caught " ++ show (e :: IOException)) (const "none") r3)
  print (stackDepth >= 0)
  print (length $!! [1, 2, 3 :: Int])
  print (fromIntegral @_ @Double (7 :: Int) / 2)
