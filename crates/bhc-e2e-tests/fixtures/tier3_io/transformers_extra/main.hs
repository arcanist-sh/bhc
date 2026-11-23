-- IdentityT, AccumT and the lazy State module names.
import Control.Monad.Trans.Accum
import Control.Monad.Trans.Class (lift)
import Control.Monad.Trans.Identity
import qualified Control.Monad.Trans.State.Lazy as LazyS
import qualified Control.Monad.Trans.State.Strict as StrictS

counted :: Monad m => AccumT [String] m Int
counted = do
  add ["one"]
  seen <- look
  add ["two"]
  return (length seen)

main :: IO ()
main = do
  n <- runIdentityT (lift (return (41 :: Int)) >>= \x -> return (x + 1))
  print n
  print (runAccum counted [])
  (r, logs) <- runAccumT counted ["start"]
  print (r, logs)
  print (LazyS.runState (LazyS.modify (+ 1) >> LazyS.get) (1 :: Int))
