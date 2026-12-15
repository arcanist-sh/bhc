{-# LANGUAGE ScopedTypeVariables #-}
-- A handler for one exception type of the program's own lets another
-- (and an ErrorCall) through to the handler for it (async's
-- `catch \BlockedIndefinitelyOnSTM -> …`).
module Main where

import Control.Exception

data Boom = Boom deriving Show
instance Exception Boom

data Bang = Bang Int deriving Show
instance Exception Bang

main :: IO ()
main = do
  r1 <- (throwIO (Bang 3) >> return "none")
          `catch` (\(e :: Bang) -> return ("inner Bang " ++ show e))
  putStrLn r1
  r2 <- ((throwIO (Bang 4) >> return "none")
           `catch` (\(_ :: Boom) -> return "wrong: Boom caught Bang"))
          `catch` (\(e :: Bang) -> return ("outer Bang " ++ show e))
  putStrLn r2
  -- `throw (ErrorCall …)` rather than `error`: GHC 9.8's `error` adds its
  -- call stack to the message, which bhc does not record.
  r3 <- ((evaluate (throw (ErrorCall "pure failure")) >> return "none")
           `catch` (\(_ :: Boom) -> return "wrong: Boom caught ErrorCall"))
          `catch` (\(e :: ErrorCall) -> return ("ErrorCall " ++ show e))
  putStrLn r3
  r4 <- (throwIO Boom >> return "none") `catch` (\(e :: SomeException) -> return ("some " ++ show e))
  putStrLn r4
  r5 <- try (throwIO (Bang 9))
  putStrLn (either (\(e :: Bang) -> "try Bang " ++ show e) (const "none") r5)
  print (toException (Bang 5))
