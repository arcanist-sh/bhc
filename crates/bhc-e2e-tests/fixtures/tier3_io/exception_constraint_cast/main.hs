{-# LANGUAGE ExistentialQuantification #-}
module Main where
import Control.Exception

data Async = forall e. Exception e => Async e
instance Show Async where show (Async e) = show e
instance Exception Async

isAsync :: Exception e => e -> Bool
isAsync e = case fromException (toException e) of
  Just (Async _) -> True
  Nothing -> False

isAsync2 :: SomeException -> Bool
isAsync2 e = case fromException e of
  Just (Async _) -> True
  Nothing -> False

main :: IO ()
main = do
  print (isAsync2 (toException (userError "a")))
  print (isAsync2 (toException (Async (userError "a"))))
  print (isAsync (userError "a"))
  print (isAsync (Async (userError "b")))
