SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2012-11-24 00:52:20'::timestamp AND p.PostTypeId=2 AND u.Views>=2;
