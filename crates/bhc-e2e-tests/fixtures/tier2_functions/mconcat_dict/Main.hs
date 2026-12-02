-- mconcat at a type variable takes the Monoid dictionary in scope.
import qualified Data.Monoid as Monoid



joinAll :: Monoid m => [m] -> m
joinAll = Monoid.mconcat

main :: IO ()
main = do
  print (joinAll ["ab", "cd"])
  print (Monoid.getSum (joinAll [Monoid.Sum 1, Monoid.Sum (2 :: Int)]))
