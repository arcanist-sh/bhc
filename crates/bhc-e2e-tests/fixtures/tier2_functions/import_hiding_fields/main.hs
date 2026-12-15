import Data.Monoid hiding (First(..))
import Data.Semigroup

main :: IO ()
main = print (getFirst (First 'a' <> First 'b'))
