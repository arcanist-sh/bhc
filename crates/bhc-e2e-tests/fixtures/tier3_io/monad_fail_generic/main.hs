-- A function generic over `MonadFail m` takes the MonadFail dictionary:
-- `fail` and `return` (its Monad superclass) dispatch at Maybe, lists, IO
-- and a user monad with its own instance (colour's `readColourName`).
import qualified Control.Monad.Fail as Fail

readName :: (Fail.MonadFail m) => String -> m Int
readName "one" = return 1
readName "two" = return 2
readName x = fail ("unknown: " ++ x)

newtype Result a = Result (Either String a) deriving Show

instance Functor Result where
  fmap f (Result r) = Result (fmap f r)

instance Applicative Result where
  pure = Result . Right
  Result (Left e) <*> _ = Result (Left e)
  Result (Right f) <*> r = fmap f r

instance Monad Result where
  Result (Left e) >>= _ = Result (Left e)
  Result (Right a) >>= k = k a

instance Fail.MonadFail Result where
  fail msg = Result (Left msg)

both :: (MonadFail m) => String -> String -> m Int
both a b = do
  x <- readName a
  y <- readName b
  return (x + y)

main :: IO ()
main = do
  print (readName "one" :: Maybe Int)
  print (readName "three" :: Maybe Int)
  print (readName "two" :: [Int], readName "four" :: [Int])
  print (readName "two" :: Result Int)
  print (readName "five" :: Result Int)
  print (both "one" "two" :: Maybe Int, both "one" "six" :: Result Int)
  n <- readName "two"
  print n
