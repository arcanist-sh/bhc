-- Control.Applicative's WrappedMonad (distributive) and Data.Semigroup's
-- stimesMonoid/stimesIdempotent (dlist).
import Control.Applicative
import qualified Data.Semigroup as S
import Data.Monoid (Sum(..))
main :: IO ()
main = do
  r <- unwrapMonad ((+) <$> WrapMonad (return 1) <*> WrapMonad (return (2 :: Int)))
  print r
  print (S.stimesMonoid (3 :: Int) "ab", getSum (S.stimesMonoid (0 :: Int) (Sum (5 :: Int))))
  print (S.stimesIdempotent (4 :: Int) (S.Max (7 :: Int)))
