import qualified Data.Semigroup as S
import Data.List.NonEmpty (NonEmpty (..))

newtype P a = P (Maybe a) deriving Show

instance Semigroup a => Semigroup (P a) where
  P a <> P b = P ((S.<>) <$> a <*> b)
  sconcat = P . fmap S.sconcat . sequence . fmap (\(P m) -> m)

joinAll :: Semigroup a => NonEmpty a -> a
joinAll = S.sconcat

main :: IO ()
main = do
  print (joinAll ("a" :| ["b", "c"]))
  print (S.sconcat (P (Just "x") :| [P (Just "y")]))
