-- stimes and sconcat: an instance's own stimes (with its context's
-- dictionary), base's default stimes, and sconcat over a NonEmpty.
import Data.List.NonEmpty (NonEmpty(..))
import Data.Semigroup

newtype Tag s a = Tag a deriving Show

instance Semigroup a => Semigroup (Tag s a) where
  Tag a <> Tag b = Tag (a <> b)
  stimes n (Tag a) = Tag (stimes n a)

newtype Cat = Cat String deriving Show

instance Semigroup Cat where
  Cat a <> Cat b = Cat (a ++ "+" ++ b)

main :: IO ()
main = do
  print (stimes (3 :: Int) (Cat "ab"))
  print (stimes (2 :: Int) (Tag (Cat "x") :: Tag () Cat))
  print (stimes (2 :: Int) "xy")
  print (sconcat ("ab" :| ["cd", "ef"]))
  print (getMax (sconcat (Max 3 :| [Max 9, Max (4 :: Int)])))
