-- fromException is Just only at the type a handler for it would catch.
{-# LANGUAGE ScopedTypeVariables #-}
import Control.Exception

data Boom = Boom String deriving Show
instance Exception Boom

data Bang = Bang deriving Show
instance Exception Bang

main :: IO ()
main = do
  let e = toException (Boom "x")
  print (fmap (\(Boom s) -> s) (fromException e :: Maybe Boom))
  print (fmap (const ()) (fromException e :: Maybe Bang))
  print (fmap (const ()) (fromException e :: Maybe ArithException))
  r <- try (evaluate (1 `div` (0 :: Int)))
  case r of
    Left (ex :: SomeException) -> do
      print (fromException ex :: Maybe ArithException)
      print (fmap (const ()) (fromException ex :: Maybe Boom))
    Right _ -> putStrLn "no"
